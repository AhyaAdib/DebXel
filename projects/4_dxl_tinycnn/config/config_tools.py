
#!/usr/bin/env python3
# TinyCNN configuration compiler.
# Master JSON -> Resolve -> Validate -> Derive -> Verilog header.

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re

from pathlib import Path
from typing import Any


# PATHS
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(__file__).resolve().parent

CONFIG_PATH = CONFIG_DIR / "dxl_tinycnn.json"

GENERATED_DIR = PROJECT_ROOT / "rtl" / "common" / "generated"
GENERATED_HEADER = GENERATED_DIR / "dxl_tinycnn_config.vh"


# BASIC UTILITIES
def require_positive_int(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")

    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def require_nonnegative_int(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")

    if value < 0:
        raise ValueError(f"{name} must be non-negative.")


def output_dimension(
    input_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
) -> int:

    numerator = input_size + 2 * padding - kernel_size

    if numerator < 0:
        raise ValueError("Kernel exceeds padded input dimensions.")

    return numerator // stride + 1


def config_hash(config: dict[str, Any]) -> str:

    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(canonical).hexdigest()


# 1. LOAD CONFIGURATION
def load_config(path: Path) -> dict[str, Any]:

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration root must be an object.")

    return config


# 2. RESOLVE ACTIVE PROFILE
def resolve_config(
    source: dict[str, Any],
) -> dict[str, Any]:

    config = copy.deepcopy(source)

    image = config["image"]
    profiles = image.get("profiles")

    if profiles is None:
        return config

    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("image.profiles must be a non-empty object.")

    active = image.get("active_profile")

    if not isinstance(active, str):
        raise ValueError("image.active_profile must be specified.")

    if active not in profiles:
        raise ValueError(
            f"Unknown image profile '{active}'. "
            f"Available: {list(profiles)}"
        )

    profile = profiles[active]

    if not isinstance(profile, dict):
        raise ValueError(f"Profile '{active}' must be an object.")

    require_positive_int(
        profile.get("width"),
        f"image.profiles.{active}.width",
    )

    require_positive_int(
        profile.get("height"),
        f"image.profiles.{active}.height",
    )

    image["input_width"] = profile["width"]
    image["input_height"] = profile["height"]

    return config


# 3. VALIDATE CONFIGURATION
def validate_config(config: dict[str, Any]) -> None:

    image = config["image"]
    conv = config["convolution"]
    transport = config["transport"]
    hardware = config["hardware"]

    # Image
    for key in (
        "input_width",
        "input_height",
        "input_channels",
        "pixel_bits",
    ):
        require_positive_int(image[key], f"image.{key}")

    if image["input_channels"] != 1:
        raise ValueError("Current implementation requires grayscale input.")

    if image["pixel_signed"] is not False:
        raise ValueError("Input pixels must be unsigned.")

    if image["pixel_bits"] % 8 != 0:
        raise ValueError("Pixel precision must be byte-aligned.")

    if image["resize_method"] not in ("bilinear", "nearest"):
        raise ValueError("Unsupported resize method.")

    if image["flatten_order"] != "row_major":
        raise ValueError("Only row-major input is supported.")

    if image["pixel_range"] != [
        0,
        (1 << image["pixel_bits"]) - 1,
    ]:
        raise ValueError("Pixel range does not match pixel_bits.")

    # Convolution
    for key in (
        "kernel_width",
        "kernel_height",
        "stride",
        "coefficient_bits",
        "accumulator_bits",
        "output_bits",
    ):
        require_positive_int(conv[key], f"convolution.{key}")

    require_nonnegative_int(
        conv["padding"],
        "convolution.padding",
    )

    coefficients = conv["kernel_coefficients"]

    if not isinstance(coefficients, list):
        raise ValueError("Kernel coefficients must be a matrix.")

    if len(coefficients) != conv["kernel_height"]:
        raise ValueError("Kernel height mismatch.")

    coeff_min = -(1 << (conv["coefficient_bits"] - 1))
    coeff_max = (1 << (conv["coefficient_bits"] - 1)) - 1

    for row in coefficients:

        if not isinstance(row, list):
            raise ValueError("Kernel rows must be lists.")

        if len(row) != conv["kernel_width"]:
            raise ValueError("Kernel width mismatch.")

        for value in row:

            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("Kernel coefficients must be integers.")

            if not coeff_min <= value <= coeff_max:
                raise ValueError(
                    f"Coefficient {value} exceeds signed "
                    f"{conv['coefficient_bits']}-bit range."
                )

    if conv["coefficient_signed"] is not True:
        raise ValueError("Signed coefficients are required.")

    if conv["accumulator_signed"] is not True:
        raise ValueError("Signed accumulation is required.")

    if conv["output_bits"] % 8 != 0:
        raise ValueError("Output precision must be byte-aligned.")

    # Output dimensions
    output_dimension(
        image["input_width"],
        conv["kernel_width"],
        conv["stride"],
        conv["padding"],
    )

    output_dimension(
        image["input_height"],
        conv["kernel_height"],
        conv["stride"],
        conv["padding"],
    )

    # Transport
    if transport["mode"] != "raw":
        raise ValueError("Current implementation requires raw transport.")

    if transport["data_bits"] != 8:
        raise ValueError("Transport requires 8-bit data.")

    if transport["payload_order"] != "row_major":
        raise ValueError("Only row-major payloads are supported.")

    # Hardware
    require_positive_int(hardware["clock_hz"], "hardware.clock_hz")
    require_positive_int(hardware["uart_baud"], "hardware.uart_baud")


# 4. DERIVE HARDWARE DIMENSIONS
def derive_config(config: dict[str, Any]) -> dict[str, int]:

    image = config["image"]
    conv = config["convolution"]

    input_width = image["input_width"]
    input_height = image["input_height"]
    channels = image["input_channels"]
    pixel_bits = image["pixel_bits"]

    output_width = output_dimension(
        input_width,
        conv["kernel_width"],
        conv["stride"],
        conv["padding"],
    )

    output_height = output_dimension(
        input_height,
        conv["kernel_height"],
        conv["stride"],
        conv["padding"],
    )

    input_pixels = input_width * input_height * channels
    input_bytes = input_pixels * pixel_bits // 8

    output_pixels = output_width * output_height
    output_bytes = output_pixels * conv["output_bits"] // 8

    return {
        "input_width": input_width,
        "input_height": input_height,
        "input_pixels": input_pixels,
        "input_bytes": input_bytes,
        "output_width": output_width,
        "output_height": output_height,
        "output_pixels": output_pixels,
        "output_bytes": output_bytes,
    }


# 5. BUILD CANONICAL HARDWARE MACROS
def hardware_macros(
    config: dict[str, Any],
    derived: dict[str, int],
) -> dict[str, Any]:

    image = config["image"]
    conv = config["convolution"]
    hardware = config["hardware"]

    macros = {
        # Input image
        "IMG_WIDTH_INPUT": derived["input_width"],
        "IMG_HEIGHT_INPUT": derived["input_height"],
        "IMG_CHANNELS_INPUT": image["input_channels"],
        "IMG_PIXEL_BITS": image["pixel_bits"],
        "IMG_PIXELS_INPUT": derived["input_pixels"],
        "IMG_BYTES_INPUT": derived["input_bytes"],

        # Convolution
        "CONVOLUTION_KERNEL_WIDTH": conv["kernel_width"],
        "CONVOLUTION_KERNEL_HEIGHT": conv["kernel_height"],
        "CONVOLUTION_STRIDE": conv["stride"],
        "CONVOLUTION_PADDING": conv["padding"],
        "CONVOLUTION_COEFF_BITS": conv["coefficient_bits"],
        "CONVOLUTION_ACCUMULATOR_BITS": conv["accumulator_bits"],
        "CONVOLUTION_OUTPUT_BITS": conv["output_bits"],

        # Output feature map
        "IMG_WIDTH_OUTPUT": derived["output_width"],
        "IMG_HEIGHT_OUTPUT": derived["output_height"],
        "IMG_PIXELS_OUTPUT": derived["output_pixels"],
        "IMG_BYTES_OUTPUT": derived["output_bytes"],

        # Hardware
        "CLOCK_HZ": hardware["clock_hz"],
        "UART_BAUD": hardware["uart_baud"],
    }

    # Export kernel coefficients dynamically.
    # Works with rectangular kernels of arbitrary dimensions.
    for row_index, row in enumerate(conv["kernel_coefficients"]):

        for col_index, value in enumerate(row):

            macros[
                f"CONVOLUTION_KERNEL_COEFF_{row_index}_{col_index}"
            ] = value

    return macros


# 6. VERILOG VALUE CONVERSION
def verilog_value(value: Any) -> str | None:

    if value is None:
        return None

    if isinstance(value, bool):
        return "1" if value else "0"

    if isinstance(value, (int, float)):
        return str(value)

    if isinstance(value, str):

        escaped = (
            value.replace("\\", "\\\\")
            .replace('"', '\\"')
        )

        return f'"{escaped}"'

    raise ValueError(
        f"Unsupported Verilog macro value: {value!r}"
    )


# 7. GENERATE HEADER
def build_header(
    config: dict[str, Any],
    source_hash: str,
) -> str:

    derived = derive_config(config)
    macros = hardware_macros(config, derived)

    lines = [
        "// AUTO-GENERATED FILE. DO NOT EDIT MANUALLY.",
        "// Source: config/dxl_tinycnn.json",
        f"// SHA256: {source_hash}",
        f"// Active profile: {config['image'].get('active_profile', 'direct')}",
        "",
        "`ifndef TINYCNN_CONFIG_VH",
        "`define TINYCNN_CONFIG_VH",
        "",
    ]

    for name, value in sorted(macros.items()):

        lines.append(
            f"`define {name} {verilog_value(value)}"
        )

    lines.extend([
        "",
        "`endif",
        "",
    ])

    return "\n".join(lines)


def generate_verilog_header(
    config: dict[str, Any],
    source_hash: str,
    check_only: bool = False,
) -> Path:

    content = build_header(config, source_hash)

    if check_only:

        if not GENERATED_HEADER.exists():
            raise RuntimeError("Generated header does not exist.")

        existing = GENERATED_HEADER.read_text(encoding="utf-8")

        if existing != content:
            raise RuntimeError(
                "Generated header is OUT OF DATE. "
                "Run the generator without --check."
            )

        return GENERATED_HEADER

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    GENERATED_HEADER.write_text(content, encoding="utf-8")

    return GENERATED_HEADER


# 8. CONFIGURATION SUMMARY
def print_summary(config: dict[str, Any], source_hash: str) -> None:

    image = config["image"]
    conv = config["convolution"]
    derived = derive_config(config)

    print("\n========== TINYCNN CONFIGURATION ==========")

    print(f"Project           : {config['project']['name']}")
    print(f"Phase             : {config['project']['phase']}")
    print(f"Active profile    : {image.get('active_profile', 'direct')}")

    print(
        f"Input image       : "
        f"{derived['input_width']} x {derived['input_height']}"
    )

    print(f"Input bytes       : {derived['input_bytes']}")
    print(f"Pixel precision   : {image['pixel_bits']} bits")

    print(f"Kernel            : {conv['kernel_name']}")

    print(
        f"Kernel dimensions : "
        f"{conv['kernel_width']} x {conv['kernel_height']}"
    )

    print(
        f"Output feature map: "
        f"{derived['output_width']} x {derived['output_height']}"
    )

    print(f"Output bytes      : {derived['output_bytes']}")
    print(f"UART baud         : {config['hardware']['uart_baud']}")
    print(f"Config SHA256     : {source_hash}")

    print("===========================================\n")


# 9. MAIN
def main() -> None:

    parser = argparse.ArgumentParser(
        description="TinyCNN JSON-to-Verilog configuration compiler."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Path to master JSON configuration.",
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether the generated header is up to date.",
    )

    args = parser.parse_args()

    source = load_config(args.config)
    source_hash = config_hash(source)

    config = resolve_config(source)

    validate_config(config)

    header = generate_verilog_header(
        config,
        source_hash,
        check_only=args.check,
    )

    print_summary(config, source_hash)

    print(f"Generated header: {header.relative_to(PROJECT_ROOT)}")

    if args.check:
        print("[PASS] Generated header matches master JSON.")


if __name__ == "__main__":
    main()
