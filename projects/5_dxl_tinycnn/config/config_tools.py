#!/usr/bin/env python3
"""Compile dxl_tinycnn.json into Verilog macros and an SV layer package."""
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


def require_int(v: Any, key: str, minimum: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{key} must be a {qualifier} integer.")
    return v


def require_bool(v: Any, key: str) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{key} must be boolean.")
    return v


def require_obj(v: Any, key: str) -> dict[str, Any]:
    if not isinstance(v, dict):
        raise ValueError(f"{key} must be an object.")
    return v


def output_dim(size: int, kernel: int, stride: int, padding: int) -> int:
    n = size + 2 * padding - kernel
    if n < 0:
        raise ValueError("Kernel exceeds padded input dimensions.")
    return n // stride + 1


def sha256_config(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return require_obj(obj, "configuration root")


def resolve_config(source: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(source)
    image = require_obj(cfg.get("image"), "image")
    profiles = image.get("profiles")
    if profiles is not None:
        require_obj(profiles, "image.profiles")
        active = image.get("active_profile")
        if active not in profiles:
            raise ValueError(f"Unknown image profile {active!r}.")
        p = require_obj(profiles[active], f"image.profiles.{active}")
        image["input_width"] = require_int(p.get("width"), f"profiles.{active}.width")
        image["input_height"] = require_int(p.get("height"), f"profiles.{active}.height")
    return cfg


def _legacy_conv_defaults(cfg: dict[str, Any], quant: dict[str, Any], layers: list[dict[str, Any]]) -> dict[str, Any]:
    first = layers[0] if layers else {}
    is_conv = first.get("type") == "conv2d"
    kw = first.get("kernel_w", 3) if is_conv else 3
    kh = first.get("kernel_h", 3) if is_conv else 3
    stride = first.get("stride", 1) if is_conv else 1
    padding = first.get("padding", 0) if is_conv else 0
    coeff_bits = quant.get("weight_bits", 8)
    acc_bits = quant.get("accumulator_bits", 32)
    out_bits = quant.get("activation_bits", 16)
    coeffs = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] if (kw == 3 and kh == 3) else [[0] * kw for _ in range(kh)]
    return {
        "kernel_width": kw,
        "kernel_height": kh,
        "stride": stride,
        "padding": padding,
        "coefficient_bits": coeff_bits,
        "accumulator_bits": acc_bits,
        "output_bits": out_bits,
        "kernel_coefficients": coeffs,
    }


def validate_and_derive(cfg: dict[str, Any]) -> dict[str, Any]:
    for section in ("hardware", "image", "transport", "model", "quantization", "cnn"):
        if section not in cfg:
            raise ValueError(f"Missing required section: {section}")

    hw, im = cfg["hardware"], cfg["image"]
    transport, model, quant, cnn = cfg["transport"], cfg["model"], cfg["quantization"], cfg["cnn"]
    for k in ("clock_hz", "uart_baud"):
        require_int(hw.get(k), f"hardware.{k}")
    for k in ("input_width", "input_height", "input_channels", "pixel_bits"):
        require_int(im.get(k), f"image.{k}")
    if require_bool(im.get("pixel_signed"), "image.pixel_signed"):
        raise ValueError("Only unsigned image pixels are currently supported.")
    if im["pixel_bits"] % 8:
        raise ValueError("image.pixel_bits must be byte-aligned.")
    if im.get("flatten_order") != "row_major" or transport.get("payload_order") != "row_major":
        raise ValueError("Only row-major image/payload ordering is supported.")
    if im.get("pixel_range") != [0, (1 << im["pixel_bits"]) - 1]:
        raise ValueError("image.pixel_range does not match pixel_bits.")

    conv = cfg.get("convolution")
    if conv is not None:
        conv = require_obj(conv, "convolution")
        for k in ("kernel_width", "kernel_height", "stride", "coefficient_bits", "accumulator_bits", "output_bits"):
            require_int(conv.get(k), f"convolution.{k}")
        require_int(conv.get("padding"), "convolution.padding", 0)
        if not require_bool(conv.get("coefficient_signed"), "convolution.coefficient_signed"):
            raise ValueError("Legacy convolution requires signed coefficients.")
        if not require_bool(conv.get("accumulator_signed"), "convolution.accumulator_signed"):
            raise ValueError("Legacy convolution requires signed accumulation.")
        coeffs = conv.get("kernel_coefficients")
        if not isinstance(coeffs, list) or len(coeffs) != conv["kernel_height"]:
            raise ValueError("convolution.kernel_coefficients height mismatch.")
        cmin, cmax = -(1 << (conv["coefficient_bits"] - 1)), (1 << (conv["coefficient_bits"] - 1)) - 1
        for ri, row in enumerate(coeffs):
            if not isinstance(row, list) or len(row) != conv["kernel_width"]:
                raise ValueError(f"convolution.kernel_coefficients[{ri}] width mismatch.")
            for x in row:
                if isinstance(x, bool) or not isinstance(x, int) or not cmin <= x <= cmax:
                    raise ValueError(f"Invalid coefficient {x!r} for signed {conv['coefficient_bits']}-bit kernel.")

    require_int(transport.get("data_bits"), "transport.data_bits")
    require_int(transport.get("stop_bits"), "transport.stop_bits")
    if transport["data_bits"] != 8:
        raise ValueError("UART data_bits must be 8.")

    require_int(model.get("num_classes"), "model.num_classes")
    classes = model.get("class_names")
    if not isinstance(classes, list) or len(classes) != model["num_classes"] or not all(isinstance(x, str) and x for x in classes):
        raise ValueError("model.class_names must contain one non-empty name per class.")

    for k in ("input_bits", "weight_bits", "bias_bits", "activation_bits", "accumulator_bits"):
        require_int(quant.get(k), f"quantization.{k}")
    for k in ("input_signed", "weight_signed", "bias_signed", "activation_signed", "accumulator_signed"):
        require_bool(quant.get(k), f"quantization.{k}")
    frac = require_int(quant.get("fractional_bits"), "quantization.fractional_bits", 0)
    if frac >= quant["accumulator_bits"]:
        raise ValueError("fractional_bits must be smaller than accumulator_bits.")

    layers = cnn.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("cnn.layers must be a non-empty list.")
    if cnn.get("data_layout") not in ("HWC", "CHW") or cnn.get("weight_layout") not in ("OHWI", "OIHW"):
        raise ValueError("Unsupported CNN data/weight layout.")

    h, w, ch = im["input_height"], im["input_width"], im["input_channels"]
    derived: list[dict[str, Any]] = []
    total_params = total_macs = 0
    names: set[str] = set()
    for idx, raw in enumerate(layers):
        layer = require_obj(raw, f"cnn.layers[{idx}]")
        name, typ = layer.get("name"), layer.get("type")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"cnn.layers[{idx}].name must be unique and non-empty.")
        names.add(name)
        if typ not in LAYER_TYPES:
            raise ValueError(f"{name}: unsupported type {typ!r}.")
        act = layer.get("activation")
        if act not in ACTIVATIONS:
            raise ValueError(f"{name}: unsupported activation {act!r}.")
        use_bias = require_bool(layer.get("use_bias"), f"{name}.use_bias")
        ih, iw, ic = h, w, ch
        kh = kw = stride = padding = 1
        pool_type = pool_h = pool_w = pool_stride = 0
        if typ == "conv2d":
            for k in ("in_channels", "out_channels", "kernel_h", "kernel_w", "stride"):
                require_int(layer.get(k), f"{name}.{k}")
            padding = require_int(layer.get("padding"), f"{name}.padding", 0)
            if layer["in_channels"] != ch:
                raise ValueError(f"{name}: in_channels={layer['in_channels']} but previous channels={ch}.")
            kh, kw, stride = layer["kernel_h"], layer["kernel_w"], layer["stride"]
            oh = output_dim(h, kh, stride, padding)
            ow = output_dim(w, kw, stride, padding)
            oc = layer["out_channels"]
            weights = oc * ic * kh * kw
            biases = oc if use_bias else 0
            macs = oh * ow * oc * kh * kw * ic
            pool = layer.get("pooling")
            if pool is not None:
                pool = require_obj(pool, f"{name}.pooling")
                if pool.get("type") not in ("max", "average"):
                    raise ValueError(f"{name}: unsupported pooling type.")
                pool_h = require_int(pool.get("kernel_h"), f"{name}.pooling.kernel_h")
                pool_w = require_int(pool.get("kernel_w"), f"{name}.pooling.kernel_w")
                pool_stride = require_int(pool.get("stride"), f"{name}.pooling.stride")
                pool_type = POOLINGS[pool["type"]]
                oh, ow = output_dim(oh, pool_h, pool_stride, 0), output_dim(ow, pool_w, pool_stride, 0)
            h, w, ch = oh, ow, oc
            out_features = 0
        else:
            in_features = h * w * ch
            if "in_features" in layer and require_int(layer["in_features"], f"{name}.in_features") != in_features:
                raise ValueError(f"{name}: in_features does not match derived value {in_features}.")
            out_features = require_int(layer.get("out_features"), f"{name}.out_features")
            weights = in_features * out_features
            biases = out_features if use_bias else 0
            macs = weights
            oh = ow = 1
            oc = out_features
            h, w, ch = 1, 1, out_features
        params = weights + biases
        total_params += params
        total_macs += macs
        derived.append({
            "index": idx, "name": name, "type": typ, "activation": act,
            "input_h": ih, "input_w": iw, "input_ch": ic, "output_h": oh, "output_w": ow,
            "output_ch": oc, "kernel_h": kh, "kernel_w": kw, "stride": stride, "padding": padding,
            "pool_type": pool_type, "pool_h": pool_h, "pool_w": pool_w, "pool_stride": pool_stride,
            "in_features": (ih * iw * ic if typ == "fully_connected" else 0),
            "out_features": out_features, "use_bias": int(use_bias), "weight_count": weights,
            "bias_count": biases, "parameter_count": params, "mac_count": macs,
        })

    return {
        "layers": derived, "num_layers": len(derived), "total_parameters": total_params,
        "total_macs": total_macs, "output_h": h, "output_w": w, "output_ch": ch,
        "output_elements": h * w * ch,
    }


def macros(cfg: dict[str, Any], d: dict[str, Any]) -> dict[str, Any]:
    im, hw, q, model, tr = cfg["image"], cfg["hardware"], cfg["quantization"], cfg["model"], cfg["transport"]
    cv = cfg.get("convolution") or _legacy_conv_defaults(cfg, q, cfg["cnn"]["layers"])
    iw, ih, ch = im["input_width"], im["input_height"], im["input_channels"]
    conv_ow = output_dim(iw, cv["kernel_width"], cv["stride"], cv["padding"])
    conv_oh = output_dim(ih, cv["kernel_height"], cv["stride"], cv["padding"])
    pix = iw * ih * ch
    m: dict[str, Any] = {
        "CLOCK_HZ": hw["clock_hz"], "UART_BAUD": hw["uart_baud"], "UART_DATA_BITS": tr["data_bits"], "UART_STOP_BITS": tr["stop_bits"],
        "IMG_W_IN": iw, "IMG_H_IN": ih, "IMG_CHANNELS_IN": ch, "IMG_PIXEL_BITS": im["pixel_bits"], "IMG_PIXELS_IN": pix,
        "IMG_BYTES_IN": pix * im["pixel_bits"] // 8,
        "CNN_NUM_LAYERS": d["num_layers"], "CNN_NUM_CLASSES": model["num_classes"],
        "CNN_TOTAL_PARAMS": d["total_parameters"], "CNN_TOTAL_PARAM_CNT": d["total_parameters"], "CNN_TOTAL_MACS": d["total_macs"],
        "CNN_OUT_W": d["output_w"], "CNN_OUT_H": d["output_h"], "CNN_OUT_CHANNELS": d["output_ch"],
        "CNN_OUTPUT_ELEMENTS": d["output_elements"], "CNN_FRAC_BITS": q["fractional_bits"],
        "CNN_INPUT_BITS": q["input_bits"], "CNN_WEIGHT_BITS": q["weight_bits"], "CNN_BIAS_BITS": q["bias_bits"],
        "CNN_ACT_BITS": q["activation_bits"], "CNN_ACC_BITS": q["accumulator_bits"],
        "CNN_INPUT_SIGNED": int(q["input_signed"]), "CNN_WEIGHT_SIGNED": int(q["weight_signed"]),
        "CNN_BIAS_SIGNED": int(q["bias_signed"]), "CNN_ACT_SIGNED": int(q["activation_signed"]),
        "CNN_ACC_SIGNED": int(q["accumulator_signed"]), "CNN_MODEL_NAME": model["name"],
        "CNN_INPUT_LAYOUT": cfg["cnn"]["data_layout"], "CNN_WEIGHT_LAYOUT": cfg["cnn"]["weight_layout"],
        "IMG_WIDTH_INPUT": iw, "IMG_HEIGHT_INPUT": ih, "IMG_CHANNELS_INPUT": ch,
        "IMG_WIDTH_OUTPUT": conv_ow, "IMG_HEIGHT_OUTPUT": conv_oh, "IMG_W_OUT": conv_ow, "IMG_H_OUT": conv_oh,
        "IMG_PIXELS_INPUT": pix, "IMG_PIXELS_OUTPUT": conv_ow * conv_oh,
        "IMG_BYTES_INPUT": pix * im["pixel_bits"] // 8,
        "IMG_BYTES_OUTPUT": conv_ow * conv_oh * cv["output_bits"] // 8,
        "CONVOLUTION_KERNEL_WIDTH": cv["kernel_width"], "CONVOLUTION_KERNEL_HEIGHT": cv["kernel_height"],
        "CONVOLUTION_STRIDE": cv["stride"], "CONVOLUTION_PADDING": cv["padding"],
        "CONVOLUTION_COEFF_BITS": cv["coefficient_bits"], "CONVOLUTION_ACCUMULATOR_BITS": cv["accumulator_bits"],
        "CONVOLUTION_OUTPUT_BITS": cv["output_bits"],
        "CONV_KERNEL_W": cv["kernel_width"], "CONV_KERNEL_H": cv["kernel_height"],
        "CNN_ACCUMULATOR_BITS": q["accumulator_bits"], "CNN_ACCUMULATOR_SIGNED": int(q["accumulator_signed"]),
        "CNN_FRACTIONAL_BITS": q["fractional_bits"], "CNN_ACTIVATION_BITS": q["activation_bits"],
        "CNN_ACTIVATION_SIGNED": int(q["activation_signed"]),
    }
    for r, row in enumerate(cv["kernel_coefficients"]):
        for c, value in enumerate(row):
            m[f"CONVOLUTION_KERNEL_COEFF_{r}_{c}"] = value
    for i, class_name in enumerate(model["class_names"]):
        m[f"CNN_CLASS_NAME_{i}"] = class_name
    return m


def v_value(value: Any) -> str:
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return str(int(value)) if isinstance(value, bool) else str(value)


def build_global_header(cfg: dict[str, Any], digest: str, d: dict[str, Any]) -> str:
    lines = [
        "// AUTO-GENERATED FILE. DO NOT EDIT.",
        "// Source: config/dxl_tinycnn.json",
        f"// SHA256: {digest}",
        f"// Active profile: {cfg['image'].get('active_profile', 'direct')}",
        "",
        "`ifndef DXL_TINYCNN_CONFIG_VH",
        "`define DXL_TINYCNN_CONFIG_VH",
        "",
    ]
    for key, value in sorted(macros(cfg, d).items()):
        lines.append(f"`define {key} {v_value(value)}")
    lines += ["", "`endif", ""]
    return "\n".join(lines)


def build_layer_package(cfg: dict[str, Any], digest: str, d: dict[str, Any]) -> str:
    fields = [
        "layer_type", "activation", "pool_type", "use_bias", "in_h", "in_w", "in_ch", "out_h", "out_w", "out_ch",
        "kernel_h", "kernel_w", "stride", "padding", "pool_h", "pool_w", "pool_stride", "in_features", "out_features",
        "weight_count", "bias_count", "param_cnt", "mac_count",
    ]
    lines = [
        "// AUTO-GENERATED FILE. DO NOT EDIT.",
        "// Source: config/dxl_tinycnn.json",
        f"// SHA256: {digest}",
        '`include "dxl_tinycnn_config.vh"',
        "",
        "package dxl_tinycnn_config_pkg;",
        "  localparam int unsigned CNN_NUM_LAYERS = `CNN_NUM_LAYERS;",
        "  typedef struct packed {",
    ]
    for f in fields:
        lines.append(f"    int unsigned {f};")
    lines += ["  } cnn_layer_cfg_t;", "", "  localparam cnn_layer_cfg_t CNN_LAYERS [0:CNN_NUM_LAYERS-1] = '{"]
    for i, layer in enumerate(d["layers"]):
        vals = [
            LAYER_TYPES[layer["type"]], ACTIVATIONS[layer["activation"]], layer["pool_type"], layer["use_bias"],
            layer["input_h"], layer["input_w"], layer["input_ch"], layer["output_h"], layer["output_w"], layer["output_ch"],
            layer["kernel_h"], layer["kernel_w"], layer["stride"], layer["padding"], layer["pool_h"], layer["pool_w"],
            layer["pool_stride"], layer["in_features"], layer["out_features"], layer["weight_count"], layer["bias_count"],
            layer["parameter_count"], layer["mac_count"],
        ]
        lines.append("    '{" + ", ".join(str(x) for x in vals) + "}" + ("," if i < len(d["layers"]) - 1 else ""))
    lines += ["  };", ""]
    param_counts = ", ".join(str(x["parameter_count"]) for x in d["layers"])
    lines.append(f"  localparam int unsigned CNN_LAYER_PARAM_CNT [0:CNN_NUM_LAYERS-1] = '{{{param_counts}}};")
    names = [json.dumps(x["name"]) for x in d["layers"]]
    lines.append(f"  localparam string CNN_LAYER_NAMES [0:CNN_NUM_LAYERS-1] = '{{{', '.join(names)}}};")
    lines += ["", "endpackage", ""]
    return "\n".join(lines)


def write_or_check(path: Path, content: str, check: bool) -> None:
    if check:
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            raise RuntimeError(f"Generated file is missing or out of date: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile TinyCNN JSON into RTL configuration files.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = load_config(args.config)
    digest = sha256_config(source)
    cfg = resolve_config(source)
    d = validate_and_derive(cfg)
    write_or_check(GLOBAL_HEADER, build_global_header(cfg, digest, d), args.check)
    write_or_check(LAYER_PACKAGE, build_layer_package(cfg, digest, d), args.check)
    print("\n========== DXL TINYCNN CONFIG ==========")
    print(f"Profile          : {cfg['image'].get('active_profile', 'direct')}")
    print(f"Input            : {cfg['image']['input_width']}x{cfg['image']['input_height']}x{cfg['image']['input_channels']}")
    print(f"Layers           : {d['num_layers']}")
    print(f"Parameters       : {d['total_parameters']}")
    print(f"MACs             : {d['total_macs']}")
    for x in d["layers"]:
        print(f"[{x['index']}] {x['name']:<16} {x['type']:<16} {x['input_h']}x{x['input_w']}x{x['input_ch']} -> {x['output_h']}x{x['output_w']}x{x['output_ch']} | params={x['parameter_count']} | MACs={x['mac_count']}")
    print(f"SHA256           : {digest}")
    print(f"Global header    : {GLOBAL_HEADER.relative_to(PROJECT_ROOT)}")
    print(f"Layer package    : {LAYER_PACKAGE.relative_to(PROJECT_ROOT)}")
    if args.check:
        print("[PASS] Generated configuration is up to date.")


if __name__ == "__main__":
    main()
