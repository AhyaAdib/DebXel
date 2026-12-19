import json
from pathlib import Path


def find_project_root():
    current = Path.cwd().resolve()

    for candidate in [current, *current.parents]:
        if (
            (candidate / "rtl").is_dir()
            and (candidate / "vivado").is_dir()
            and (candidate / "host").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate the DXL TinyCNN project root."
    )


PROJECT_ROOT = find_project_root()

cells = []


def md(source):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True)
    })


def code(source):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True)
    })


# ============================================================
# 00 — TITLE
# ============================================================

md("""# DXL TinyCNN — Image-to-FPGA Host Validation

**Workspace:** DebXel  
**Project:** 2_dxl_tinycnn  
**Target:** Cmod S7-25 (Spartan-7)  
**FPGA top:** `uart_echo_top`

## Objective

Build a reproducible host-side image preprocessing and
UART validation workflow.

The notebook covers:

1. Image acquisition.
2. Grayscale conversion and resizing.
3. Pixel matrix inspection.
4. Row-major byte serialization.
5. Convolution dimension calculation.
6. Payload visualization.
7. UART port discovery.
8. UART echo validation.
9. Image payload transmission.
10. Data integrity analysis.

### Architecture boundary

The current FPGA implementation provides UART echo.

Successful echo proves byte transport integrity only.
It does not prove FPGA image buffering or CNN inference.
""")

# ============================================================
# 01 — ENVIRONMENT
# ============================================================

md("""## 01 — Environment and Dependencies

Use the existing DebXel Python virtual environment.

Required libraries:

- NumPy: pixel arrays and numerical processing.
- Pillow: image acquisition and preprocessing.
- Matplotlib: image and payload visualization.
- PySerial: UART communication.
""")

code("""import sys
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import serial
import serial.tools.list_ports

print("Python:", sys.version)
print("Executable:", sys.executable)
print("NumPy:", np.__version__)
print("Pillow:", Image.__version__)
print("PySerial:", serial.__version__)
""")

# ============================================================
# 02 — CENTRAL CONFIGURATION
# ============================================================

md("""## 02 — Central Configuration

All experiment settings are maintained in this cell.

Change the image resolution here instead of modifying
individual processing cells.

### Available image configurations

| Level | Width | Height | Input bytes |
|---|---:|---:|---:|
| Level 1 | 16 | 16 | 256 |
| Level 2/3 target | 32 | 32 | 1,024 |

The configuration also controls UART parameters,
convolution dimensions, image paths, and test execution.

Run this cell before executing the remaining notebook.
""")

code("""# =========================================================
# EXPERIMENT CONFIGURATION
# =========================================================

# ---------- PROJECT ----------
def find_project_root():
    current = Path.cwd().resolve()

    for candidate in [current, *current.parents]:
        if (
            (candidate / "rtl").is_dir()
            and (candidate / "vivado").is_dir()
            and (candidate / "host").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate the DXL TinyCNN project root."
    )


PROJECT_ROOT = find_project_root()

# ---------- IMAGE CONFIGURATION ----------
IMAGE_WIDTH = 32
IMAGE_HEIGHT = 32

IMAGE_PATH = (
    PROJECT_ROOT
    / "host"
    / "images"
    / "sample.png"
)

IMAGE_RESAMPLING = Image.Resampling.LANCZOS
IMAGE_MODE = "L"

# ---------- CONVOLUTION CONFIGURATION ----------
KERNEL_SIZE = 3
CONV_STRIDE = 1
CONV_PADDING = 0

OUTPUT_DATA_TYPE = np.int32

# ---------- FPGA CONFIGURATION ----------
FPGA_CLOCK_HZ = 12_000_000
BAUD_RATE = 115_200

UART_DIVIDER = round(FPGA_CLOCK_HZ / BAUD_RATE)

UART_BYTESIZE = serial.EIGHTBITS
UART_PARITY = serial.PARITY_NONE
UART_STOPBITS = serial.STOPBITS_ONE

# ---------- SERIAL CONFIGURATION ----------
SERIAL_PORT = "/dev/ttyUSB0"
SERIAL_TIMEOUT = 3.0
SERIAL_WRITE_TIMEOUT = 3.0

# ---------- EXPERIMENT CONTROL ----------
RUN_UART_TEST = False
RUN_IMAGE_TEST = False

# ---------- DERIVED PARAMETERS ----------
IMAGE_SIZE = IMAGE_WIDTH * IMAGE_HEIGHT

CONV_OUTPUT_WIDTH = (
    IMAGE_WIDTH + 2 * CONV_PADDING - KERNEL_SIZE
) // CONV_STRIDE + 1

CONV_OUTPUT_HEIGHT = (
    IMAGE_HEIGHT + 2 * CONV_PADDING - KERNEL_SIZE
) // CONV_STRIDE + 1

CONV_OUTPUT_SIZE = (
    CONV_OUTPUT_WIDTH * CONV_OUTPUT_HEIGHT
)

INPUT_PAYLOAD_BYTES = IMAGE_SIZE
OUTPUT_PAYLOAD_BYTES = (
    CONV_OUTPUT_SIZE * np.dtype(OUTPUT_DATA_TYPE).itemsize
)

EXPECTED_BAUD_RATE = (
    FPGA_CLOCK_HZ / UART_DIVIDER
)

# ---------- CONFIGURATION REPORT ----------
print("========== EXPERIMENT CONFIGURATION ==========")

print("Project root:", PROJECT_ROOT)

print("\\nIMAGE")
print("Dimensions:", IMAGE_WIDTH, "x", IMAGE_HEIGHT)
print("Pixels:", IMAGE_SIZE)
print("Input bytes:", INPUT_PAYLOAD_BYTES)

print("\\nCONVOLUTION")
print("Kernel:", KERNEL_SIZE, "x", KERNEL_SIZE)
print("Stride:", CONV_STRIDE)
print("Padding:", CONV_PADDING)
print("Output:", CONV_OUTPUT_WIDTH, "x", CONV_OUTPUT_HEIGHT)
print("Output elements:", CONV_OUTPUT_SIZE)
print("Output storage:", OUTPUT_PAYLOAD_BYTES, "bytes")

print("\\nUART")
print("Clock:", FPGA_CLOCK_HZ)
print("Requested baud:", BAUD_RATE)
print("Divider:", UART_DIVIDER)
print("Nominal actual baud:", EXPECTED_BAUD_RATE)
print("Serial port:", SERIAL_PORT)

assert IMAGE_WIDTH > 0 and IMAGE_HEIGHT > 0
assert KERNEL_SIZE > 0
assert CONV_STRIDE > 0
assert CONV_OUTPUT_WIDTH > 0
assert CONV_OUTPUT_HEIGHT > 0

print("\\nConfiguration validated.")
""")

# ============================================================
# 03 — IMAGE ACQUISITION
# ============================================================

md("""## 03 — Image Acquisition

Load the original image without modifying its source file.

The image is converted into RGB for consistent inspection.
Grayscale conversion happens in the next stage.

The input file is selected through `IMAGE_PATH` in the
central configuration cell.
""")

code("""print("Project root:", PROJECT_ROOT)
print("Image path:", IMAGE_PATH)

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}\\n"
        "Update IMAGE_PATH in the configuration cell."
    )

original_image = Image.open(IMAGE_PATH).convert("RGB")

print("Original dimensions:", original_image.size)
print("Original mode:", original_image.mode)

display(original_image)
""")

# ============================================================
# 04 — IMAGE PREPROCESSING
# ============================================================

md("""## 04 — Image Preprocessing

Processing sequence:

1. Convert the original image to grayscale.
2. Resize it to the configured dimensions.
3. Preserve unsigned 8-bit pixel representation.

Each grayscale pixel is represented by:

\\[
0 \\leq P(x,y) \\leq 255
\\]

The output resolution is determined entirely by
`IMAGE_WIDTH` and `IMAGE_HEIGHT`.
""")

code("""grayscale_image = original_image.convert(IMAGE_MODE)

processed_image = grayscale_image.resize(
    (IMAGE_WIDTH, IMAGE_HEIGHT),
    IMAGE_RESAMPLING
)

print("Processed dimensions:", processed_image.size)
print("Processed mode:", processed_image.mode)

display(processed_image)
""")

# ============================================================
# 05 — PIXEL MATRIX
# ============================================================

md("""## 05 — Pixel Matrix Inspection

Convert the processed image into a NumPy array.

Expected properties:

- Shape: `(IMAGE_HEIGHT, IMAGE_WIDTH)`
- Data type: `uint8`
- Number of elements: `IMAGE_SIZE`
- Pixel range: 0–255
""")

code("""pixel_matrix = np.asarray(
    processed_image,
    dtype=np.uint8
)

assert pixel_matrix.shape == (
    IMAGE_HEIGHT,
    IMAGE_WIDTH
)

assert pixel_matrix.dtype == np.uint8
assert pixel_matrix.size == IMAGE_SIZE

print("Matrix shape:", pixel_matrix.shape)
print("Data type:", pixel_matrix.dtype)
print("Minimum pixel:", pixel_matrix.min())
print("Maximum pixel:", pixel_matrix.max())
print("Total pixels:", pixel_matrix.size)

print("\\nPixel matrix:")
print(pixel_matrix)
""")

# ============================================================
# 06 — SERIALIZATION
# ============================================================

md("""## 06 — Pixel Serialization

UART transfers sequential bytes rather than two-dimensional
image matrices.

We therefore flatten the matrix using row-major ordering.

\\[
P_{0,0}, P_{0,1}, \\ldots,
P_{1,0}, \\ldots, P_{H-1,W-1}
\\]

Each pixel occupies exactly one byte.

The resulting payload is:

\\[
N_{bytes} = IMAGE\\_WIDTH \\times IMAGE\\_HEIGHT
\\]
""")

code("""image_payload = pixel_matrix.flatten(
    order="C"
).tobytes()

payload_array = np.frombuffer(
    image_payload,
    dtype=np.uint8
)

assert len(image_payload) == INPUT_PAYLOAD_BYTES

print("Payload length:", len(image_payload))
print("Expected length:", IMAGE_SIZE)

print("\\nFirst 16 bytes:")
print(list(image_payload[:16]))

print("\\nFirst 16 bytes (hex):")
print(image_payload[:16].hex(" "))

print("\\nLast 16 bytes:")
print(list(image_payload[-16:]))
""")

# ============================================================
# 07 — VISUALIZATION
# ============================================================

md("""## 07 — Image and Payload Visualization

Visualize:

1. The processed grayscale image.
2. The serialized pixel sequence.
3. The grayscale pixel distribution.

These plots help detect incorrect resizing, unexpected
pixel ranges, and serialization problems.
""")

code("""fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 4)
)

axes[0].imshow(
    pixel_matrix,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0].set_title(
    f"{IMAGE_WIDTH} x {IMAGE_HEIGHT} Grayscale"
)

axes[0].axis("off")

axes[1].plot(
    payload_array,
    linewidth=0.8
)

axes[1].set_title("Serialized Pixel Values")
axes[1].set_xlabel("Byte Index")
axes[1].set_ylabel("Grayscale Value")
axes[1].grid(True)

axes[2].hist(
    payload_array,
    bins=32,
    range=(0, 256)
)

axes[2].set_title("Pixel Distribution")
axes[2].set_xlabel("Grayscale Value")
axes[2].set_ylabel("Frequency")
axes[2].grid(True)

plt.tight_layout()
plt.show()
""")

# ============================================================
# 08 — CONVOLUTION DIMENSIONS
# ============================================================

md("""## 08 — Convolution Dimension Analysis

Calculate the output dimensions of a valid convolution.

For a square kernel:

\\[
O = \\left\\lfloor
\\frac{I + 2P - K}{S}
\\right\\rfloor + 1
\\]

Where:

- I: input dimension
- P: padding
- K: kernel dimension
- S: stride

This calculation is a host-side reference.
It does not mean the FPGA convolution engine is implemented.
""")

code("""print("========== CONVOLUTION REFERENCE ==========")

print(
    f"Input: {IMAGE_WIDTH} x {IMAGE_HEIGHT}"
)

print(
    f"Kernel: {KERNEL_SIZE} x {KERNEL_SIZE}"
)

print("Stride:", CONV_STRIDE)
print("Padding:", CONV_PADDING)

print(
    f"Output: {CONV_OUTPUT_WIDTH} "
    f"x {CONV_OUTPUT_HEIGHT}"
)

print("Output elements:", CONV_OUTPUT_SIZE)

print(
    "INT32 output storage:",
    OUTPUT_PAYLOAD_BYTES,
    "bytes"
)

print("\\nExpected architecture:")
print(
    f"{IMAGE_SIZE} input pixels -> "
    f"{CONV_OUTPUT_SIZE} convolution outputs"
)
""")

# ============================================================
# 09 — LOCAL ROUND TRIP
# ============================================================

md("""## 09 — Local Payload Integrity

Before using physical UART, validate the local conversion.

Reconstruct a byte array from the serialized payload,
reshape it, and compare it against the original matrix.

This verifies the host-side serialization process.
""")

code("""reconstructed_matrix = np.frombuffer(
    image_payload,
    dtype=np.uint8
).reshape(
    IMAGE_HEIGHT,
    IMAGE_WIDTH
)

local_integrity = np.array_equal(
    pixel_matrix,
    reconstructed_matrix
)

print("Original shape:", pixel_matrix.shape)
print("Reconstructed shape:", reconstructed_matrix.shape)
print("Payload bytes:", len(image_payload))
print("Local integrity:", local_integrity)

assert local_integrity
""")

# ============================================================
# 10 — UART DISCOVERY
# ============================================================

md("""## 10 — UART Port Discovery

Detect available serial interfaces.

The board does not need to be connected to execute
the host-side image processing stages.
""")

code("""available_ports = list(
    serial.tools.list_ports.comports()
)

if not available_ports:
    print("No serial ports detected.")
else:
    for port in available_ports:
        print(
            f"Device: {port.device} | "
            f"Description: {port.description}"
        )
""")

# ============================================================
# 11 — UART EXCHANGE
# ============================================================

md("""## 11 — UART Echo Validation

Current communication architecture:

Python TX → FPGA RX → FPGA TX → Python RX.

The first test uses a small known byte sequence.

Expected test bytes:

`41 42 00 FF A5`

The test is disabled by default.

Enable it only after programming the FPGA and confirming
the correct serial port.

The FPGA currently implements byte echo, not image parsing.
""")

code("""test_payload = bytes([
    0x41,
    0x42,
    0x00,
    0xFF,
    0xA5
])


def uart_exchange(payload, port=SERIAL_PORT):
    with serial.Serial(
        port=port,
        baudrate=BAUD_RATE,
        bytesize=UART_BYTESIZE,
        parity=UART_PARITY,
        stopbits=UART_STOPBITS,
        timeout=SERIAL_TIMEOUT,
        write_timeout=SERIAL_WRITE_TIMEOUT
    ) as connection:

        time.sleep(0.1)
        connection.reset_input_buffer()

        written = connection.write(payload)
        connection.flush()

        received = connection.read(len(payload))

    return written, received


if RUN_UART_TEST:

    written, received = uart_exchange(test_payload)

    print("Written:", written)
    print("Expected:", test_payload.hex(" "))
    print("Received:", received.hex(" "))
    print("Match:", received == test_payload)

    assert written == len(test_payload)
    assert received == test_payload

else:
    print("UART test skipped.")
    print("Set RUN_UART_TEST = True in configuration.")
""")

# ============================================================
# 12 — IMAGE TRANSMISSION
# ============================================================

md("""## 12 — Image Payload Transmission

After successful small-payload echo validation, transmit
the complete grayscale image.

For the current configuration:

- 16×16: 256 bytes.
- 32×32: 1,024 bytes.

The expected response is an identical byte sequence.

**Important:** This is only a UART transport experiment.
The current echo RTL does not implement an image buffer,
packet parser, or convolution engine.
""")

code("""if RUN_IMAGE_TEST:

    written, received_image = uart_exchange(
        image_payload
    )

    print("Transmitted bytes:", written)
    print("Received bytes:", len(received_image))

    image_integrity = (
        received_image == image_payload
    )

    print("Image payload integrity:", image_integrity)

    assert written == len(image_payload)
    assert image_integrity, "Image UART echo mismatch"

    received_matrix = np.frombuffer(
        received_image,
        dtype=np.uint8
    ).reshape(
        IMAGE_HEIGHT,
        IMAGE_WIDTH
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 4)
    )

    axes[0].imshow(
        pixel_matrix,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0].set_title("Original Payload")

    axes[1].imshow(
        received_matrix,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[1].set_title("Received UART Echo")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

else:
    print("Image UART test skipped.")
    print("Set RUN_IMAGE_TEST = True in configuration.")
""")

# ============================================================
# 13 — INTEGRITY ANALYSIS
# ============================================================

md("""## 13 — Data Integrity Analysis

Compare expected and received byte sequences.

Metrics:

- Expected bytes.
- Received bytes.
- Matching bytes.
- Mismatched bytes.
- Mismatch indices.
- Overall integrity.

The function also handles incomplete transmissions.
""")

code("""def validate_payload(expected, received):

    expected = np.frombuffer(
        expected,
        dtype=np.uint8
    )

    received = np.frombuffer(
        received,
        dtype=np.uint8
    )

    mismatch_count = abs(
        len(expected) - len(received)
    )

    common_length = min(
        len(expected),
        len(received)
    )

    mismatch_indices = np.flatnonzero(
        expected[:common_length]
        != received[:common_length]
    )

    mismatch_count += len(mismatch_indices)

    return {
        "expected_bytes": int(len(expected)),
        "received_bytes": int(len(received)),
        "matching_bytes": int(
            common_length - len(mismatch_indices)
        ),
        "mismatched_bytes": int(mismatch_count),
        "mismatch_indices": mismatch_indices.tolist(),
        "integrity": (
            len(expected) == len(received)
            and mismatch_count == 0
        )
    }


local_result = validate_payload(
    image_payload,
    reconstructed_matrix.tobytes()
)

print(json.dumps(local_result, indent=4))
""")

# ============================================================
# 14 — EXPERIMENT REPORT
# ============================================================

md("""## 14 — Experiment Results

Generate a report using the current notebook execution.

Physical UART results are only marked successful when
the corresponding test has actually been executed.
""")

code("""experiment_results = {
    "experiment": "DXL TinyCNN Image-to-FPGA",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "configuration": {
        "image_width": IMAGE_WIDTH,
        "image_height": IMAGE_HEIGHT,
        "input_pixels": IMAGE_SIZE,
        "input_payload_bytes": INPUT_PAYLOAD_BYTES,
        "kernel_size": KERNEL_SIZE,
        "convolution_output_width": CONV_OUTPUT_WIDTH,
        "convolution_output_height": CONV_OUTPUT_HEIGHT,
        "convolution_output_elements": CONV_OUTPUT_SIZE,
        "output_storage_bytes": OUTPUT_PAYLOAD_BYTES,
        "baud_rate": BAUD_RATE
    },

    "results": {
        "image_acquisition": "COMPLETED",
        "grayscale_conversion": "COMPLETED",
        "image_resizing": "COMPLETED",
        "pixel_serialization": "COMPLETED",
        "local_integrity": (
            "PASS" if local_integrity else "FAIL"
        ),
        "uart_echo": (
            "TEST ENABLED"
            if RUN_UART_TEST else "NOT TESTED"
        ),
        "image_uart": (
            "TEST ENABLED"
            if RUN_IMAGE_TEST else "NOT TESTED"
        ),
        "fpga_image_processing": "NOT IMPLEMENTED"
    }
}

print(
    json.dumps(
        experiment_results,
        indent=4
    )
)
""")

# ============================================================
# 15 — NEXT DEVELOPMENT STEPS
# ============================================================

md("""## 15 — Development Roadmap

### Host-side validation

- [x] Environment and dependency verification.
- [x] Configurable image dimensions.
- [x] Grayscale conversion.
- [x] Pixel matrix visualization.
- [x] Row-major serialization.
- [x] Local payload integrity.
- [ ] Physical UART echo test.
- [ ] Physical 32×32 image transmission.

### FPGA-side development

- [ ] Audit image buffer capacity.
- [ ] Audit UART packet receiver.
- [ ] Audit pixel counter width.
- [ ] Audit convolution window generation.
- [ ] Audit convolution controller.
- [ ] Verify output dimensions.
- [ ] Verify arithmetic and accumulator widths.
- [ ] Implement and verify 32×32 processing.

### Integration

- [ ] Establish image packet protocol.
- [ ] Receive image on FPGA.
- [ ] Store image in FPGA memory.
- [ ] Execute convolution.
- [ ] Return computation results.
- [ ] Compare against Python reference.

---

## Conclusion

The host pipeline is resolution-independent.

Changing `IMAGE_WIDTH` and `IMAGE_HEIGHT` in the
configuration cell updates image preprocessing,
serialization, visualization, and convolution reference
dimensions automatically.

The next milestone is physical UART validation followed
by FPGA-side 32×32 compatibility verification.

**End of notebook.**
""")

# ============================================================
# NOTEBOOK METADATA AND EXPORT
# ============================================================

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (DebXel)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12.3"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

OUTPUT_PATH = (
    PROJECT_ROOT
    / "host"
    / "notebooks"
    / "image_to_fpga.ipynb"
)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_PATH.write_text(
    json.dumps(
        notebook,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\\n========== NOTEBOOK CREATED ==========")
print("Output:", OUTPUT_PATH)
print("Total cells:", len(cells))
print("Notebook format:", notebook["nbformat"])
