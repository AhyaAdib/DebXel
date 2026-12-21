
#!/usr/bin/env python3
#Load, validate and generate hardware constants from the master JSON.

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "dxl_tinycnn.json"
GENERATED_DIR = PROJECT_ROOT / "rtl" / "common" / "generated"
GENERATED_HEADER = GENERATED_DIR / "dxl_tinycnn_config.vh"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    validate_config(config)
    return config


def output_dimension(
    input_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
) -> int:
    numerator = input_size + 2 * padding - kernel_size

    if numerator < 0:
        raise ValueError("Kernel is larger than the padded input.")

    return numerator // stride + 1


def validate_config(config: dict[str, Any]) -> None:
    image = config["image"]
    conv = config["convolution"]
    transport = config["transport"]
    hardware = config["hardware"]

    # Image checks
    for key in ("input_width", "input_height", "input_channels", "pixel_bits"):
        if not isinstance(image[key], int) or image[key] <= 0:
            raise ValueError(f"image.{key} must be a positive integer.")

    if image["input_channels"] != 1:
        raise ValueError("WP01 currently supports grayscale input only.")

    if image["resize_method"] not in ("bilinear", "nearest"):
        raise ValueError("Unsupported resize method.")

    if image["pixel_signed"]:
        raise ValueError("WP01 expects unsigned image pixels.")

    if image["flatten_order"] != "row_major":
        raise ValueError("Only row-major image flattening is supported.")

    # Convolution checks
    for key in (
        "kernel_width",
        "kernel_height",
        "stride",
        "coefficient_bits",
        "accumulator_bits",
    ):
        if not isinstance(conv[key], int) or conv[key] <= 0:
            raise ValueError(f"convolution.{key} must be positive.")

    if not isinstance(conv["padding"], int) or conv["padding"] < 0:
        raise ValueError("convolution.padding must be a non-negative integer.")

    coefficients = conv["kernel_coefficients"]

    if len(coefficients) != conv["kernel_height"]:
        raise ValueError("Kernel row count does not match kernel_height.")

    for row in coefficients:
        if len(row) != conv["kernel_width"]:
            raise ValueError("Kernel column count does not match kernel_width.")

    coeff_min = -(2 ** (conv["coefficient_bits"] - 1))
    coeff_max = (2 ** (conv["coefficient_bits"] - 1)) - 1

    for row in coefficients:
        for value in row:
            if not isinstance(value, int):
                raise ValueError("Kernel coefficients must be integers.")
            if not coeff_min <= value <= coeff_max:
                raise ValueError(
                    f"Coefficient {value} does not fit signed "
                    f"{conv['coefficient_bits']}-bit representation."
                )

    output_width = output_dimension(
        image["input_width"],
        conv["kernel_width"],
        conv["stride"],
        conv["padding"],
    )
    output_height = output_dimension(
        image["input_height"],
        conv["kernel_height"],
        conv["stride"],
        conv["padding"],
    )

    # Transport and board checks
    if transport["mode"] != "raw":
        raise ValueError("WP01 transport mode must be raw.")

    if transport["data_bits"] != 8:
        raise ValueError("Raw image transport currently requires 8-bit bytes.")

    if hardware["clock_hz"] <= 0 or hardware["uart_baud"] <= 0:
        raise ValueError("Clock and UART baud must be positive.")

    if output_width <= 0 or output_height <= 0:
        raise ValueError("Invalid output dimensions.")


def config_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(canonical).hexdigest()


def generate_verilog_header(config: dict[str, Any]) -> Path:
    image = config["image"]
    conv = config["convolution"]
    hardware = config["hardware"]

    output_width = output_dimension(
        image["input_width"],
        conv["kernel_width"],
        conv["stride"],
        conv["padding"],
    )
    output_height = output_dimension(
        image["input_height"],
        conv["kernel_height"],
        conv["stride"],
        conv["padding"],
    )

    macros = {
        "DXL_INPUT_WIDTH": image["input_width"],
        "DXL_INPUT_HEIGHT": image["input_height"],
        "DXL_INPUT_CHANNELS": image["input_channels"],
        "DXL_PIXEL_BITS": image["pixel_bits"],
        "DXL_KERNEL_WIDTH": conv["kernel_width"],
        "DXL_KERNEL_HEIGHT": conv["kernel_height"],
        "DXL_STRIDE": conv["stride"],
        "DXL_PADDING": conv["padding"],
        "DXL_COEFFICIENT_BITS": conv["coefficient_bits"],
        "DXL_ACCUMULATOR_BITS": conv["accumulator_bits"],
        "DXL_OUTPUT_WIDTH": output_width,
        "DXL_OUTPUT_HEIGHT": output_height,
        "DXL_OUTPUT_PIXELS": output_width * output_height,
        "DXL_CLOCK_HZ": hardware["clock_hz"],
        "DXL_UART_BAUD": hardware["uart_baud"],
    }
    
    # Export every coefficient as a Verilog macro.
    for row_index, row in enumerate(conv["kernel_coefficients"]):
        for col_index, value in enumerate(row):
            macros[f"DXL_KERNEL_{row_index}_{col_index}"] = value
    
    lines = [
        "// AUTO-GENERATED FILE. DO NOT EDIT MANUALLY.",
        "// Source: config/dxl_tinycnn.json",
        f"// SHA256: {config_hash(config)}",
        "",
        "`ifndef DXL_TINYCNN_CONFIG_VH",
        "`define DXL_TINYCNN_CONFIG_VH",
        "",
    ]

    for name, value in macros.items():
        lines.append(f"`define {name} {value}")

    lines.extend(["", "`endif", ""])

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_HEADER.write_text("\n".join(lines), encoding="utf-8")

    return GENERATED_HEADER


def print_summary(config: dict[str, Any]) -> None:
    image = config["image"]
    conv = config["convolution"]

    out_w = output_dimension(
        image["input_width"],
        conv["kernel_width"],
        conv["stride"],
        conv["padding"],
    )
    out_h = output_dimension(
        image["input_height"],
        conv["kernel_height"],
        conv["stride"],
        conv["padding"],
    )

    payload_bytes = (
        image["input_width"]
        * image["input_height"]
        * image["input_channels"]
    )

    print("=== DXL TINYCNN CONFIGURATION ===")
    print(f"Input image       : {image['input_width']} x {image['input_height']}")
    print(f"Pixel format      : unsigned {image['pixel_bits']}-bit grayscale")
    print(f"Resize method     : {image['resize_method']}")
    print(f"Kernel            : {conv['kernel_name']}")
    print(f"Kernel dimensions : {conv['kernel_width']} x {conv['kernel_height']}")
    print(f"Stride / padding  : {conv['stride']} / {conv['padding']}")
    print(f"Output feature map: {out_w} x {out_h}")
    print(f"Output values     : {out_w * out_h}")
    print(f"Raw payload       : {payload_bytes} bytes")
    print(f"UART baud         : {config['hardware']['uart_baud']}")
    print(f"Config SHA256     : {config_hash(config)}")


def main() -> None:
    config = load_config()
    header = generate_verilog_header(config)

    print_summary(config)
    print(f"\nGenerated header : {header.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
