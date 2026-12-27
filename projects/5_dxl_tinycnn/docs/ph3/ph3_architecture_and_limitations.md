# PH3 Architecture and Limitations

## 1. Objective

PH3 establishes the host-side numerical reference and FPGA
communication baseline for DXL TinyCNN.

The initial convolution workload is Sobel-X.

## 2. System Architecture

```text
Host Computer
    |
    v
Image Loading and Preprocessing
    |
    v
Grayscale / Resize / uint8 Quantization
    |
    v
Row-major Serialization
    |
    v
UART 115200 baud
    |
    v
FPGA UART RX
    |
    v
FIFO
    |
    v
FPGA UART TX
    |
    v
Host Payload Reconstruction
    |
    v
Python Sobel-X Reference
    |
    v
Signed Feature Map
    |
    v
Visualization and Validation
```

## 3. Configuration Source

Master configuration:

`config/dxl_tinycnn.json`

Generated RTL configuration:

`rtl/common/generated/dxl_tinycnn_config.vh`

The JSON configuration is the authoritative source.

## 4. Numerical Contract

- Input pixels: unsigned 8-bit.
- Pixel range: 0 to 255.
- Kernel coefficients: signed 8-bit.
- Product: signed 16-bit.
- Accumulator: signed 32-bit.
- Output: signed INT32.
- Rounding: none.
- Overflow: wrap.
- Activation: none.

## 5. Verified Host Functionality

- Image loading and preprocessing.
- Configurable image resizing.
- Deterministic pixel quantization.
- Row-major payload serialization.
- UART payload integrity verification.
- Python Sobel-X convolution.
- Signed feature-map visualization.
- Golden vector generation.
- Independent numerical verification.

## 6. Verified FPGA Functionality

- UART reception.
- FIFO buffering.
- UART transmission.
- Physical 256-byte image payload echo.

## 7. Not Yet Implemented in FPGA

- Sobel-X convolution datapath.
- Sliding-window architecture.
- Line buffers.
- Multiply-accumulate datapath.
- FPGA feature-map generation.
- FPGA-side activation or classification.

## 8. Validation Boundary

Successful UART echo proves that the FPGA communication
path correctly returned the transmitted payload.

It does not prove that FPGA convolution has been implemented.

Python remains the numerical reference for subsequent RTL
simulation and hardware comparison.

## 9. Next Development Direction

The next hardware implementation should include:

1. Pixel input buffering.
2. Sliding-window generation.
3. Signed coefficient multiplication.
4. Accumulator implementation.
5. Feature-map output.
6. RTL comparison against Python golden vectors.
7. Timing and resource utilization analysis.
