
# PH3 — Configuration Specification

## Source of truth

`config/dxl_tinycnn.json` is the authoritative project configuration.

All manual changes to image dimensions, convolution parameters,
arithmetic widths, and transport settings must be made there.

## Configuration flow

1. Python loads the JSON.
2. The validator checks dimensions, coefficient ranges, and transport settings.
3. Derived dimensions are calculated.
4. The generator creates `rtl/common/generated/dxl_tinycnn_config.vh`.
5. Host-side Python uses the same JSON for image preprocessing and
   reference calculations.
6. RTL consumes the generated Verilog header.

Never manually modify generated configuration files.

## Initial WP01 baseline

| Parameter | Initial value |
|---|---:|
| Input width | 16 |
| Input height | 16 |
| Input channels | 1 |
| Pixel format | unsigned 8-bit |
| Resize | bilinear |
| Kernel | Sobel-X |
| Kernel dimensions | 3 x 3 |
| Stride | 1 |
| Padding | 0 |
| Accumulator | signed 32-bit |
| Transport | raw UART bytes |
| UART baud | 115200 |

## Derived dimensions

For valid convolution:

`output = floor((input + 2 * padding - kernel) / stride) + 1`

Initial output feature map: 14 x 14.

## Raw transport

The host sends unsigned grayscale pixel bytes in row-major order.

There is no packet header or checksum in this WP01 baseline.
The expected input payload is 256 bytes.

## Scope boundary

PH3 establishes configuration, image preprocessing, and a Python
golden reference.

The existing UART echo path validates byte transport only.
FPGA-side convolution belongs to later phases.
