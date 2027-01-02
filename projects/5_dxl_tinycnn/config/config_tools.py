# Compile dxl_tinycnn.json into Verilog macros and an SV layer package

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(__file__).resolve().parent
CONFIG_PATH = CONFIG_DIR / "dxl_tinycnn.json"
GENERATED_DIR = PROJECT_ROOT / "rtl" / "common" / "generated"
GLOBAL_HEADER = GENERATED_DIR / "dxl_tinycnn_config.vh"
LAYER_PACKAGE = GENERATED_DIR / "dxl_tinycnn_config_pkg.sv"

LAYER_TYPES = {"conv2d": 1, "fully_connected": 2}
ACTIVATIONS = {"none": 0, "relu": 1}
POOLINGS = {"none": 0, "max": 1, "average": 2}
ROUNDING_MODES = {"none", "round_to_nearest", "truncate"}
OVERFLOW_MODES = {"wrap", "saturate"}
DATA_LAYOUTS = {"HWC", "CHW"}
WEIGHT_LAYOUTS = {"OHWI", "OIHW"}

REQUIRED_SECTIONS = (
    "hardware", "image", "transport", "model", "quantization", "cnn", "memory",
    "compute", "control", "communication", "execution", "verification", "arithmetic",
)
QUANT_SIGNALS = ("input", "weight", "bias", "activation", "accumulator")

# JSON key -> constant suffix (PKT_TYPE_<suffix>)
PACKET_TYPES = {
    "image": "IMAGE", "inference_request": "INFERENCE",
    "classification_result": "RESULT", "status": "STATUS", "error": "ERROR",
}
ERROR_CODES = (
    "invalid_sync", "unsupported_type", "invalid_length", "crc_mismatch",
    "no_valid_image", "busy", "incomplete_packet", "uart_transport",
)
# TYPE (1) + SEQ (1) + LEN (2)
HEADER_NON_SYNC_BYTES = 4

# Field order of cnn_layer_cfg_t: (SV name, derived layer key)
LAYER_FIELDS = (
    ("layer_type", "type"), ("activation", "activation"),
    ("pool_type", "pool_type"), ("use_bias", "use_bias"),
    ("in_h", "input_h"), ("in_w", "input_w"), ("in_ch", "input_ch"),
    ("conv_h", "conv_h"), ("conv_w", "conv_w"),
    ("out_h", "output_h"), ("out_w", "output_w"), ("out_ch", "output_ch"),
    ("kernel_h", "kernel_h"), ("kernel_w", "kernel_w"),
    ("stride", "stride"), ("padding", "padding"),
    ("pool_h", "pool_h"), ("pool_w", "pool_w"), ("pool_stride", "pool_stride"),
    ("in_features", "in_features"), ("out_features", "out_features"),
    ("weight_count", "weight_count"), ("bias_count", "bias_count"),
    ("param_cnt", "parameter_count"), ("mac_count", "mac_count"),
)


# Validation helpers

def require_int(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    if value < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{name} must be {qualifier}.")
    return value


def require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean.")
    return value


def require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def require_obj(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object.")
    return value


def require_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list.")
    return value


def require_choice(value: Any, choices: set[str], name: str) -> str:
    if value not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}. Received: {value!r}")
    return value


# General helpers

def output_dim(size: int, kernel: int, stride: int, padding: int) -> int:
    numerator = size + 2 * padding - kernel
    if numerator < 0:
        raise ValueError(f"Kernel {kernel} exceeds padded input dimension {size}.")
    return numerator // stride + 1


def sha256_config(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return require_obj(json.load(file), "configuration root")


def resolve_config(source: dict[str, Any]) -> dict[str, Any]:
    # Apply the active image profile to a copy
    config = copy.deepcopy(source)
    image = require_obj(config.get("image"), "image")
    profiles = image.get("profiles")
    if profiles is None:
        return config

    if not require_obj(profiles, "image.profiles"):
        raise ValueError("image.profiles cannot be empty.")
    active = require_str(image.get("active_profile"), "image.active_profile")
    if active not in profiles:
        raise ValueError(
            f"Unknown image profile {active!r}. Available profiles: {list(profiles)}"
        )

    prefix = f"image.profiles.{active}"
    profile = require_obj(profiles[active], prefix)
    for axis in ("width", "height"):
        image[f"input_{axis}"] = require_int(profile.get(axis), f"{prefix}.{axis}")
    return config


# Section validation

def validate_image(image: dict[str, Any]) -> None:
    for key in ("input_width", "input_height", "input_channels", "pixel_bits"):
        require_int(image.get(key), f"image.{key}")
    if require_bool(image.get("pixel_signed"), "image.pixel_signed"):
        raise ValueError("Image input currently requires unsigned pixels.")
    if image["pixel_bits"] % 8 != 0:
        raise ValueError("Image pixels must be byte-aligned.")

    expected_range = [0, (1 << image["pixel_bits"]) - 1]
    if image.get("pixel_range") != expected_range:
        raise ValueError(f"image.pixel_range must equal {expected_range}.")

    color_mode = image.get("color_mode")
    expected_channels = {"grayscale": 1, "rgb": 3}
    if color_mode in expected_channels:
        channels = expected_channels[color_mode]
        if image["input_channels"] != channels:
            raise ValueError(f"{color_mode} requires {channels} input channel(s).")

    if image.get("resize_method") not in ("bilinear", "nearest"):
        raise ValueError("Unsupported image.resize_method.")
    if image.get("flatten_order") != "row_major":
        raise ValueError("Only row-major image ordering is supported.")


def validate_quantization(quant: dict[str, Any]) -> None:
    for signal in QUANT_SIGNALS:
        require_int(quant.get(f"{signal}_bits"), f"quantization.{signal}_bits")
    for signal in QUANT_SIGNALS:
        require_bool(quant.get(f"{signal}_signed"), f"quantization.{signal}_signed")

    frac = require_int(quant.get("fractional_bits"), "quantization.fractional_bits", 0)
    for key in ("activation_bits", "accumulator_bits"):
        if frac >= quant[key]:
            raise ValueError(f"fractional_bits must be smaller than {key}.")

    require_choice(quant.get("rounding"), ROUNDING_MODES, "quantization.rounding")
    require_choice(quant.get("overflow"), OVERFLOW_MODES, "quantization.overflow")


def validate_hardware(hardware: dict[str, Any], transport: dict[str, Any]) -> None:
    for key in ("board", "fpga_part"):
        require_str(hardware.get(key), f"hardware.{key}")
    for key in ("clock_hz", "uart_baud"):
        require_int(hardware.get(key), f"hardware.{key}")
    for key in ("data_bits", "stop_bits", "chunk_size"):
        require_int(transport.get(key), f"transport.{key}")

    if transport["data_bits"] != 8:
        raise ValueError("UART currently supports 8-bit data only.")
    if transport.get("payload_order") != "row_major":
        raise ValueError("Only row-major UART payloads are supported.")
    if transport.get("mode") not in ("raw", "packet"):
        raise ValueError("Unsupported transport.mode.")


def validate_model(model: dict[str, Any], cnn: dict[str, Any]) -> None:
    require_str(model.get("name"), "model.name")
    classes = require_list(model.get("class_names"), "model.class_names")

    if len(classes) != require_int(model.get("num_classes"), "model.num_classes"):
        raise ValueError("model.class_names length must equal model.num_classes.")
    if not all(isinstance(name, str) and name.strip() for name in classes):
        raise ValueError("Class names must be non-empty strings.")
    if len(set(classes)) != len(classes):
        raise ValueError("Class names must be unique.")
    if model.get("input_layout") != cnn.get("data_layout"):
        raise ValueError("model.input_layout must match cnn.data_layout.")

    require_choice(cnn.get("data_layout"), DATA_LAYOUTS, "cnn.data_layout")
    require_choice(cnn.get("weight_layout"), WEIGHT_LAYOUTS, "cnn.weight_layout")


def require_byte(value: Any, name: str) -> int:
    if require_int(value, name, 0) > 0xFF:
        raise ValueError(f"{name} must fit in one byte.")
    return value


def validate_communication(comm: dict[str, Any]) -> None:
    sync = require_list(comm.get("sync_bytes"), "communication.sync_bytes")
    if len(sync) != 2:
        raise ValueError("communication.sync_bytes must contain exactly 2 bytes.")
    for i, value in enumerate(sync):
        require_byte(value, f"communication.sync_bytes[{i}]")

    for section, keys in (("packet_types", PACKET_TYPES), ("error_codes", ERROR_CODES)):
        values = require_obj(comm.get(section), f"communication.{section}")
        if set(values) != set(keys):
            raise ValueError(f"communication.{section} must define exactly {sorted(keys)}.")
        for key, value in values.items():
            require_byte(value, f"communication.{section}.{key}")
        if len(set(values.values())) != len(values):
            raise ValueError(f"communication.{section} values must be unique.")

    crc = require_obj(comm.get("crc"), "communication.crc")
    require_str(crc.get("name"), "communication.crc.name")
    if crc.get("width") != 16:
        raise ValueError("Only a 16-bit CRC is supported.")
    for key in ("poly", "init", "xor_out", "check_123456789"):
        if require_int(crc.get(key), f"communication.crc.{key}", 0) > 0xFFFF:
            raise ValueError(f"communication.crc.{key} must fit in 16 bits.")
    if crc16(b"123456789", crc) != crc["check_123456789"]:
        raise ValueError("communication.crc.check_123456789 does not match poly/init/xor_out.")

    for section, keys in (
        ("result_payload", ("class_bytes", "logit_bytes", "cycle_bytes")),
        ("error_payload", ("code_bytes", "type_bytes", "detail_bytes")),
    ):
        values = require_obj(comm.get(section), f"communication.{section}")
        for key in keys:
            require_int(values.get(key), f"communication.{section}.{key}")


def crc16(data: bytes, crc: dict[str, Any]) -> int:
    # MSB-first CRC-16, matches the RTL
    reg = crc["init"]
    for byte in data:
        reg ^= byte << 8
        for _ in range(8):
            reg = ((reg << 1) ^ crc["poly"] if reg & 0x8000 else reg << 1) & 0xFFFF
    return reg ^ crc["xor_out"]


def packet_macros(
    comm: dict[str, Any], derived: dict[str, Any], image_bytes: int
) -> dict[str, int]:
    result, error, crc = comm["result_payload"], comm["error_payload"], comm["crc"]
    result_bytes = (result["class_bytes"]
                    + derived["output_elements"] * result["logit_bytes"]
                    + result["cycle_bytes"])
    error_bytes = sum(error[k] for k in ("code_bytes", "type_bytes", "detail_bytes"))
    max_bytes = max(image_bytes, result_bytes, error_bytes)
    if max_bytes > 0xFFFF:
        raise ValueError("Packet payload does not fit the 16-bit length field.")

    return {
        "PKT_SYNC_BYTE_0": comm["sync_bytes"][0],
        "PKT_SYNC_BYTE_1": comm["sync_bytes"][1],
        "PKT_SYNC_BYTES": len(comm["sync_bytes"]),
        "PKT_HEADER_NON_SYNC_BYTES": HEADER_NON_SYNC_BYTES,
        "PKT_CRC_BYTES": crc["width"] // 8,
        **{f"PKT_TYPE_{s}": comm["packet_types"][k] for k, s in PACKET_TYPES.items()},
        "PKT_MAX_IMAGE_PAYLOAD_BYTES": image_bytes,
        "PKT_MAX_PAYLOAD_BYTES": max_bytes,
        "PKT_RESULT_PAYLOAD_BYTES": result_bytes,
        "PKT_ERROR_PAYLOAD_BYTES": error_bytes,
        "PKT_CRC_POLY": crc["poly"],
        "PKT_CRC_INIT": crc["init"],
        "PKT_CRC_XOR_OUT": crc["xor_out"],
        "PKT_CRC_CHECK_123456789": crc["check_123456789"],
        **{f"PKT_ERR_{k.upper()}": comm["error_codes"][k] for k in ERROR_CODES},
    }


# Layer derivation

def derive_layers(image: dict[str, Any], cnn: dict[str, Any]) -> dict[str, Any]:
    height, width, channels = (
        image["input_height"], image["input_width"], image["input_channels"]
    )

    layers = require_list(cnn.get("layers"), "cnn.layers")
    if not layers:
        raise ValueError("cnn.layers must contain at least one layer.")
    if "num_layers" in cnn:
        declared = require_int(cnn["num_layers"], "cnn.num_layers")
        if declared != len(layers):
            raise ValueError(
                f"cnn.num_layers={declared}, but cnn.layers contains {len(layers)} layers."
            )

    derived_layers: list[dict[str, Any]] = []
    layer_names: set[str] = set()
    largest_feature_map = height * width * channels
    has_fc = False

    for index, raw in enumerate(layers):
        layer = require_obj(raw, f"cnn.layers[{index}]")
        name = require_str(layer.get("name"), f"cnn.layers[{index}].name")
        if name in layer_names:
            raise ValueError(f"Duplicate layer name: {name}")
        layer_names.add(name)

        layer_type = layer.get("type")
        if layer_type not in LAYER_TYPES:
            raise ValueError(f"{name}: unsupported layer type {layer_type!r}.")
        activation = require_choice(
            layer.get("activation"), set(ACTIVATIONS), f"{name}.activation"
        )
        use_bias = require_bool(layer.get("use_bias"), f"{name}.use_bias")

        input_h, input_w, input_ch = height, width, channels

        # Defaults for layers without conv/pooling
        kernel_h = kernel_w = stride = pool_h = pool_w = pool_stride = 1
        padding = pool_type = in_features = out_features = 0
        conv_h, conv_w = height, width

        if layer_type == "conv2d":
            if has_fc:
                raise ValueError(
                    f"{name}: convolution cannot follow a fully connected layer."
                )
            for key in ("in_channels", "out_channels", "kernel_h", "kernel_w", "stride"):
                require_int(layer.get(key), f"{name}.{key}")
            padding = require_int(layer.get("padding"), f"{name}.padding", 0)
            if layer["in_channels"] != input_ch:
                raise ValueError(
                    f"{name}: expected {input_ch} input channels, "
                    f"received {layer['in_channels']}."
                )

            kernel_h, kernel_w = layer["kernel_h"], layer["kernel_w"]
            stride = layer["stride"]
            conv_h = output_dim(input_h, kernel_h, stride, padding)
            conv_w = output_dim(input_w, kernel_w, stride, padding)
            output_ch = layer["out_channels"]
            weight_count = output_ch * input_ch * kernel_h * kernel_w
            bias_count = output_ch if use_bias else 0
            mac_count = conv_h * conv_w * weight_count

            # Pooling after convolution
            output_h, output_w = conv_h, conv_w
            pooling = layer.get("pooling")
            if pooling is not None:
                prefix = f"{name}.pooling"
                require_obj(pooling, prefix)
                pool_type = POOLINGS[require_choice(
                    pooling.get("type"), {"max", "average"}, f"{prefix}.type"
                )]
                pool_h, pool_w, pool_stride = (
                    require_int(pooling.get(key), f"{prefix}.{key}")
                    for key in ("kernel_h", "kernel_w", "stride")
                )
                output_h = output_dim(conv_h, pool_h, pool_stride, 0)
                output_w = output_dim(conv_w, pool_w, pool_stride, 0)

        else:  # Fully connected
            has_fc = True
            if index != len(layers) - 1:
                raise ValueError(f"{name}: fully connected layer must be the final layer.")
            in_features = height * width * channels
            if "in_features" in layer:
                configured = require_int(layer["in_features"], f"{name}.in_features")
                if configured != in_features:
                    raise ValueError(
                        f"{name}: configured in_features={configured}, "
                        f"expected {in_features}."
                    )
            out_features = require_int(layer.get("out_features"), f"{name}.out_features")
            weight_count = mac_count = in_features * out_features
            bias_count = out_features if use_bias else 0
            output_h, output_w, output_ch = 1, 1, out_features

        output_elements = output_h * output_w * output_ch
        height, width, channels = output_h, output_w, output_ch
        largest_feature_map = max(
            largest_feature_map, input_h * input_w * input_ch, output_elements
        )

        derived_layers.append({
            "index": index, "name": name, "type": layer_type,
            "activation": activation, "use_bias": int(use_bias),
            "input_h": input_h, "input_w": input_w, "input_ch": input_ch,
            "conv_h": conv_h, "conv_w": conv_w,
            "output_h": output_h, "output_w": output_w, "output_ch": output_ch,
            "output_elements": output_elements,
            "kernel_h": kernel_h, "kernel_w": kernel_w,
            "stride": stride, "padding": padding,
            "pool_type": pool_type, "pool_h": pool_h, "pool_w": pool_w,
            "pool_stride": pool_stride,
            "in_features": in_features, "out_features": out_features,
            "weight_count": weight_count, "bias_count": bias_count,
            "parameter_count": weight_count + bias_count, "mac_count": mac_count,
        })

    def total(key: str) -> int:
        return sum(layer[key] for layer in derived_layers)

    return {
        "layers": derived_layers,
        "num_layers": len(derived_layers),
        "input_h": image["input_height"],
        "input_w": image["input_width"],
        "input_ch": image["input_channels"],
        "output_h": height,
        "output_w": width,
        "output_ch": channels,
        "output_elements": height * width * channels,
        "total_weights": total("weight_count"),
        "total_biases": total("bias_count"),
        "total_parameters": total("parameter_count"),
        "total_macs": total("mac_count"),
        "max_feature_map_elements": largest_feature_map,
    }


def validate_and_derive(config: dict[str, Any]) -> dict[str, Any]:
    for section in REQUIRED_SECTIONS:
        if section not in config:
            raise ValueError(f"Missing configuration section: {section}")
        require_obj(config[section], section)

    validate_image(config["image"])
    validate_hardware(config["hardware"], config["transport"])
    validate_quantization(config["quantization"])
    validate_model(config["model"], config["cnn"])
    validate_communication(config["communication"])
    derived = derive_layers(config["image"], config["cnn"])
    if derived["output_elements"] != config["model"]["num_classes"]:
        raise ValueError(
            f"cnn output elements ({derived['output_elements']}) must equal "
            f"model.num_classes ({config['model']['num_classes']})."
        )
    return derived


# Verilog header

def build_macros(config: dict[str, Any], derived: dict[str, Any]) -> dict[str, Any]:
    image, hardware = config["image"], config["hardware"]
    transport, quant = config["transport"], config["quantization"]
    model, cnn = config["model"], config["cnn"]
    input_pixels = image["input_width"] * image["input_height"] * image["input_channels"]

    macros = {
        # Hardware
        "CLOCK_HZ": hardware["clock_hz"],
        "UART_BAUD": hardware["uart_baud"],
        "UART_DATA_BITS": transport["data_bits"],
        "UART_STOP_BITS": transport["stop_bits"],
        # Image input
        "IMG_W_IN": image["input_width"],
        "IMG_H_IN": image["input_height"],
        "IMG_CHANNELS_IN": image["input_channels"],
        "IMG_PIXEL_BITS": image["pixel_bits"],
        "IMG_PIXELS_IN": input_pixels,
        "IMG_BYTES_IN": input_pixels * image["pixel_bits"] // 8,
        # CNN topology
        "CNN_NUM_LAYERS": derived["num_layers"],
        "CNN_NUM_CLASSES": model["num_classes"],
        "CNN_TOTAL_PARAMS": derived["total_parameters"],
        "CNN_TOTAL_WEIGHTS": derived["total_weights"],
        "CNN_TOTAL_BIASES": derived["total_biases"],
        "CNN_TOTAL_MACS": derived["total_macs"],
        # CNN input/output
        "CNN_INPUT_H": derived["input_h"],
        "CNN_INPUT_W": derived["input_w"],
        "CNN_INPUT_CHANNELS": derived["input_ch"],
        "CNN_OUT_H": derived["output_h"],
        "CNN_OUT_W": derived["output_w"],
        "CNN_OUT_CHANNELS": derived["output_ch"],
        "CNN_OUTPUT_ELEMENTS": derived["output_elements"],
        # Layout
        "CNN_MODEL_NAME": model["name"],
        "CNN_INPUT_LAYOUT": cnn["data_layout"],
        "CNN_WEIGHT_LAYOUT": cnn["weight_layout"],
        "CNN_FRAC_BITS": quant["fractional_bits"],
        "CNN_FRACTIONAL_BITS": quant["fractional_bits"],  # alias
    }

    # Quantization macros and long-name aliases
    for signal, short in zip(QUANT_SIGNALS, ("INPUT", "WEIGHT", "BIAS", "ACT", "ACC")):
        names = [short]
        if short in ("ACT", "ACC"):
            names.append(signal.upper())
        for alias in names:
            macros[f"CNN_{alias}_BITS"] = quant[f"{signal}_bits"]
            macros[f"CNN_{alias}_SIGNED"] = int(quant[f"{signal}_signed"])

    # Legacy aliases for the first conv layer
    first_conv = next((x for x in derived["layers"] if x["type"] == "conv2d"), None)
    if first_conv is not None:
        macros.update({
            "CONV_KERNEL_H": first_conv["kernel_h"],
            "CONV_KERNEL_W": first_conv["kernel_w"],
            "CONVOLUTION_KERNEL_HEIGHT": first_conv["kernel_h"],
            "CONVOLUTION_KERNEL_WIDTH": first_conv["kernel_w"],
        })

    # Packet protocol
    macros.update(packet_macros(config["communication"], derived, macros["IMG_BYTES_IN"]))

    for index, class_name in enumerate(model["class_names"]):
        macros[f"CNN_CLASS_NAME_{index}"] = class_name
    return macros


def verilog_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    raise ValueError(f"Unsupported Verilog macro value: {value!r}")


def build_global_header(
    config: dict[str, Any], digest: str, derived: dict[str, Any]
) -> str:
    macros = build_macros(config, derived)
    return "\n".join([
        "// AUTO-GENERATED FILE. DO NOT EDIT.",
        "// Source: config/dxl_tinycnn.json",
        f"// SHA256: {digest}",
        f"// Active profile: {config['image'].get('active_profile', 'direct')}",
        "",
        "`ifndef DXL_TINYCNN_CONFIG_VH",
        "`define DXL_TINYCNN_CONFIG_VH",
        "",
        *(f"`define {k} {verilog_value(v)}" for k, v in sorted(macros.items())),
        "",
        "`endif",
        "",
    ])


# SystemVerilog package

def build_protocol_section() -> list[str]:
    # Typed SV view of the PKT_* macros
    def param(sv_type: str, name: str, macro: str) -> str:
        return f"  localparam {sv_type:<12} {name:<26} = `{macro};"

    word = "logic [15:0]"
    return [
        "  // ---------------- Packet protocol ----------------",
        "  // Frame: SYNC0 SYNC1 TYPE SEQ LEN_LO LEN_HI PAYLOAD CRC_LO CRC_HI",
        *(param("byte", f"SYNC_BYTE_{i}", f"PKT_SYNC_BYTE_{i}") for i in (0, 1)),
        *(param("int", n, f"PKT_{n}")
          for n in ("SYNC_BYTES", "HEADER_NON_SYNC_BYTES", "CRC_BYTES")),
        "",
        *(param("byte", f"PKT_TYPE_{s}", f"PKT_TYPE_{s}") for s in PACKET_TYPES.values()),
        "",
        param("int", "MAX_IMAGE_PAYLOAD_BYTES", "PKT_MAX_IMAGE_PAYLOAD_BYTES"),
        param("int", "MAX_PACKET_PAYLOAD_BYTES", "PKT_MAX_PAYLOAD_BYTES"),
        param("int", "RESULT_PAYLOAD_BYTES", "PKT_RESULT_PAYLOAD_BYTES"),
        param("int", "ERROR_PAYLOAD_BYTES", "PKT_ERROR_PAYLOAD_BYTES"),
        param("int", "NUM_RESULT_CLASSES", "CNN_NUM_CLASSES"),
        "",
        param(word, "CRC16_POLY", "PKT_CRC_POLY"),
        param(word, "CRC16_INIT", "PKT_CRC_INIT"),
        param(word, "CRC16_XOR_OUT", "PKT_CRC_XOR_OUT"),
        param(word, "CRC16_CHECK_123456789", "PKT_CRC_CHECK_123456789"),
        "",
        *(param("byte", f"ERR_{k.upper()}", f"PKT_ERR_{k.upper()}") for k in ERROR_CODES),
        "",
        "  // One-byte CRC update (MSB first), used by testbenches.",
        "  function automatic logic [15:0] crc16_ccitt_false_byte(",
        "    input logic [15:0] crc_in,",
        "    input logic [7:0]  data_byte",
        "  );",
        "    logic [15:0] crc_work;",
        "    crc_work = crc_in ^ {data_byte, 8'h00};",
        "    for (int b = 0; b < 8; b++) begin",
        "      if (crc_work[15])",
        "        crc_work = (crc_work << 1) ^ CRC16_POLY;",
        "      else",
        "        crc_work = crc_work << 1;",
        "    end",
        "    return crc_work ^ CRC16_XOR_OUT;",
        "  endfunction",
        "",
    ]


def build_layer_package(
    config: dict[str, Any], digest: str, derived: dict[str, Any]
) -> str:
    layers = derived["layers"]

    def layer_row(layer: dict[str, Any]) -> str:
        encoded = {
            **layer,
            "type": LAYER_TYPES[layer["type"]],
            "activation": ACTIVATIONS[layer["activation"]],
        }
        return "'{" + ", ".join(str(encoded[key]) for _, key in LAYER_FIELDS) + "}"

    def array_param(sv_type: str, name: str, values: Any) -> str:
        return (
            f"  localparam {sv_type} {name} "
            f"[0:CNN_LAYER_COUNT-1] = '{{{', '.join(map(str, values))}}};"
        )

    case_arms = "\n".join(
        f"      {i}: return CNN_LAYERS[{i}];" for i in range(len(layers))
    )

    return "\n".join([
        "// AUTO-GENERATED FILE. DO NOT EDIT.",
        "// Source: config/dxl_tinycnn.json",
        f"// SHA256: {digest}",
        "",
        '`include "dxl_tinycnn_config.vh"',
        "",
        "package dxl_tinycnn_config_pkg;",
        "",
        "  localparam int unsigned CNN_LAYER_COUNT = `CNN_NUM_LAYERS;",
        "",
        "  typedef struct packed {",
        *(f"    int unsigned {field};" for field, _ in LAYER_FIELDS),
        "  } cnn_layer_cfg_t;",
        "",
        "  localparam cnn_layer_cfg_t CNN_LAYERS [0:CNN_LAYER_COUNT-1] = '{",
        ",\n".join(f"    {layer_row(layer)}" for layer in layers),
        "  };",
        "",
        array_param("int unsigned", "CNN_LAYER_PARAM_CNT",
                    (x["parameter_count"] for x in layers)),
        array_param("int unsigned", "CNN_LAYER_WEIGHT_CNT",
                    (x["weight_count"] for x in layers)),
        array_param("int unsigned", "CNN_LAYER_BIAS_CNT",
                    (x["bias_count"] for x in layers)),
        # Names for debug and verification
        array_param("string", "CNN_LAYER_NAMES",
                    (json.dumps(x["name"]) for x in layers)),
        "",
        "  function automatic cnn_layer_cfg_t get_layer_cfg(input int unsigned idx);",
        "    case (idx)",
        case_arms,
        "      default: return '0;",
        "    endcase",
        "  endfunction",
        "",
        *build_protocol_section(),
        "endpackage",
        "",
    ])

# Output and CLI

def write_or_check(path: Path, content: str, check: bool) -> None:
    if check:
        if not path.exists():
            raise RuntimeError(f"Generated file is missing: {path}")
        if path.read_text(encoding="utf-8") != content:
            raise RuntimeError(
                f"Generated file is OUT OF DATE: {path}\n"
                "Run config_tools.py without --check."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def print_summary(
    config: dict[str, Any], derived: dict[str, Any], digest: str
) -> None:
    image, hardware = config["image"], config["hardware"]
    quant = config["quantization"]
    double, single = "=" * 64, "-" * 64

    print(f"\n{double}\nDXL TINYCNN CONFIGURATION\n{double}")
    print(f"Profile           : {image.get('active_profile', 'direct')}")
    print(
        f"Input             : {image['input_width']} x "
        f"{image['input_height']} x {image['input_channels']}"
    )
    print(f"Input format      : {quant['input_bits']}-bit")
    print(f"Weight format     : {quant['weight_bits']}-bit")
    print(f"Accumulator       : {quant['accumulator_bits']}-bit")
    print(f"Fractional bits   : {quant['fractional_bits']}")

    print(f"{single}\nCNN ARCHITECTURE\n{single}")
    print(f"Layer count       : {derived['num_layers']}")
    print(f"Total weights     : {derived['total_weights']}")
    print(f"Total biases      : {derived['total_biases']}")
    print(f"Total parameters  : {derived['total_parameters']}")
    print(f"Total MACs        : {derived['total_macs']}")
    print(
        f"Final output      : {derived['output_h']} x "
        f"{derived['output_w']} x {derived['output_ch']}"
    )
    print(f"Largest feature map: {derived['max_feature_map_elements']} elements")
    print(single)

    for x in derived["layers"]:
        print(
            f"[{x['index']}] {x['name']:<14} {x['type']:<16} "
            f"{x['input_h']}x{x['input_w']}x{x['input_ch']} -> "
            f"{x['output_h']}x{x['output_w']}x{x['output_ch']}"
        )
        print(
            f"    Weights={x['weight_count']} Bias={x['bias_count']} "
            f"Params={x['parameter_count']} MACs={x['mac_count']}"
        )

    print(single)
    print(f"FPGA              : {hardware['fpga_part']}")
    print(f"Clock             : {hardware['clock_hz']} Hz")
    print(f"UART              : {hardware['uart_baud']} baud")
    print(f"SHA256            : {digest}")
    print(f"{double}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=(
        "Compile the master TinyCNN JSON "
        "into Verilog and SystemVerilog configuration files."
    ))
    parser.add_argument("--config", type=Path, default=CONFIG_PATH,
                        help="Master JSON configuration path.")
    parser.add_argument("--check", action="store_true",
                        help="Check generated files without overwriting them.")
    parser.add_argument("--global-output", type=Path, default=GLOBAL_HEADER,
                        help="Output path for the global Verilog header.")
    parser.add_argument("--package-output", type=Path, default=LAYER_PACKAGE,
                        help="Output path for the SystemVerilog layer package.")
    args = parser.parse_args()

    source = load_config(args.config)
    digest = sha256_config(source)  # hash the original JSON
    config = resolve_config(source)
    derived = validate_and_derive(config)

    header = build_global_header(config, digest, derived)
    package = build_layer_package(config, digest, derived)
    write_or_check(args.global_output, header, args.check)
    write_or_check(args.package_output, package, args.check)

    print_summary(config, derived, digest)
    print(f"Global header : {args.global_output}")
    print(f"Layer package : {args.package_output}")
    print("[PASS] Both generated files match the master JSON." if args.check
          else "[PASS] Configuration generation completed.")


if __name__ == "__main__":
    main()
