# DebXel D3 PH4: Track A
# WP01 Architecture Specification and Configuration Baseline

**Project:** `4_dxl_tinycnn`  
**Workspace:** `DebXel`  
**Branch:** `dec/bw1/d3/ph4/track_a`  
**Target board:** Digilent Cmod S7-25  
**Target FPGA:** `xc7s25csga225-1`  
**Engineering phase:** D3_PH4  
**Document:** WP01 Architecture Specification  
**Status:** Architecture decisions confirmed: implementation baseline  
**Version:** 0.2.0  
**Date:** 2026-12-21

---

## 1. Purpose

This document establishes the architecture baseline for DebXel D3 PH4 Track A.

PH4 transitions the project from the PH3 software-reference and UART-transport milestone toward an FPGA-based configurable convolution accelerator.

The architecture must:

- Preserve the verified PH3 software reference and golden vectors.
- Support configurable image dimensions and convolution parameters.
- Use one JSON master configuration as the source of truth.
- Generate Verilog configuration definitions from that JSON.
- Implement a sequential MAC-based convolution datapath.
- Use streaming line buffers rather than a full-frame input buffer.
- Use synchronous valid/ready interfaces between major hardware modules.
- Support future architectural improvements without prematurely implementing PH5 or PH6 functionality.
- Provide enough verification and documentation to make the design reproducible.

This specification records the confirmed WP01 decisions. It does not claim that the hardware modules have already been implemented.

## 2. Current project directory

The current project root is:

```text
projects/4_dxl_tinycnn/
```

Current directory structure:

```text
projects/4_dxl_tinycnn/
├── config
│   ├── config_tools.py
│   ├── dxl_tinycnn.json
│   └── dxl_tinycnn.json.bak
├── constraints
│   └── Cmod-S7-25-Master.xdc
├── docs
│   ├── board_configuration.md
│   ├── ph2
│   ├── ph3
│   │   ├── config_specs.md
│   │   └── ph3_architecture_and_limitations.md
│   └── ph4
│       └── architecture.md
├── host
│   ├── config
│   ├── create_image_notebook.py
│   ├── images
│   │   └── sample.png
│   ├── notebooks
│   │   └── image_to_fpga.ipynb
│   └── scripts
├── reference
│   ├── expected_outputs
│   ├── input_images
│   ├── ph3_golden_vectors.npz
│   └── preprocessed
├── reports
│   ├── ph3
│   │   ├── ph3_validation_report.md
│   │   └── uart_echo_evidence.json
│   └── uart_fifo
│       ├── reports.txt
│       ├── uart_echo_fifo_drc.rpt
│       ├── uart_echo_fifo_hold.rpt
│       ├── uart_echo_fifo_methodology.rpt
│       ├── uart_echo_fifo_power.rpt
│       ├── uart_echo_fifo_setup.rpt
│       ├── uart_echo_fifo_timing.rpt
│       └── uart_echo_fifo_utilization_impl.rpt
├── rtl
│   ├── common
│   │   ├── generated
│   │   │   └── dxl_tinycnn_config.vh
│   │   └── sync_fifo.v
│   ├── communication
│   │   ├── uart_rx.v
│   │   └── uart_tx.v
│   ├── compute
│   ├── control
│   ├── convolution
│   ├── memory
│   └── top
│       ├── uart_echo_fifo_top.v
│       └── uart_echo_top.v
├── simulation
│   ├── scripts
│   │   └── run_uart_tests.sh
│   ├── testbench
│   │   ├── sync_fifo_tb.v
│   │   ├── uart_echo_fifo_tb.v
│   │   ├── uart_rx_tb.v
│   │   └── uart_tx_tb.v
│   └── waveform
└── vivado
    └── 4_dxl_tinycnn
        ├── 4_dxl_tinycnn.cache
        │   └── wt
        ├── 4_dxl_tinycnn.hw
        │   └── 4_dxl_tinycnn.lpr
        ├── 4_dxl_tinycnn.ip_user_files
        ├── 4_dxl_tinycnn.sim
        └── 4_dxl_tinycnn.xpr


```

The existing structure is retained. PH4 should populate the existing `compute`, `control`, `convolution`, and `memory` directories instead of creating a second RTL hierarchy.

### 2.1 Historical naming

The previous PH3 project was identified as `3_dxl_tinycnn`. The current working directory is now `4_dxl_tinycnn`.

The logical project identity and all new PH4-generated artifacts must consistently use the current project identity. Historical PH3 reports and evidence should retain their original names and contents.

Do not rename historical PH3 evidence merely to make the directory names uniform.

## 3. PH3 inheritance and engineering boundary

PH3 established a verified software-reference and UART byte-transport foundation.

Reusable components include:

| Component | PH3 status | PH4 treatment |
|---|---|---|
| UART RX | Existing RTL | Reuse |
| UART TX | Existing RTL | Reuse |
| Synchronous FIFO | Existing RTL | Reuse, review interface |
| UART echo top | Existing RTL | Retain as transport test top |
| Python convolution reference | Existing host implementation | Preserve as reference oracle |
| Golden vectors | Existing NPZ file | Preserve and use for RTL verification |
| JSON configuration | Existing master config | Extend for PH4 |
| Verilog generated header | Existing generated artifact | Regenerate from master JSON |

### 3.1 Important limitation

The PH3 UART implementation transfers and echoes bytes. It is not a hardware convolution engine.

PH3's Python convolution reference and golden vectors provide the expected mathematical results, but the FPGA has not yet been demonstrated to perform the convolution through a hardware MAC datapath.

PH4 must not describe the PH3 UART echo test as an FPGA convolution test.

### 3.2 PH3 output contract

The PH3 reference uses:

- Grayscale unsigned 8-bit input pixels.
- Row-major input ordering.
- Sobel-X as the initial convolution kernel.
- Signed 8-bit coefficients.
- Signed 32-bit accumulation/output representation.
- No rounding.
- Wrap overflow behavior.
- No activation function.
- Little-endian output serialization.

For a valid 3×3 convolution with stride 1 and no padding:

$$
W_{out} = W_{in} - K_w + 1
$$

$$
H_{out} = H_{in} - K_h + 1
$$

For a 16×16 input:

$$
W_{out}=H_{out}=14
$$

For a 32×32 input:

$$
W_{out}=H_{out}=30
$$

These dimensions are part of the PH4 reference contract.

The PH3 golden vectors remain immutable historical references. New PH4 vectors should be generated separately when new configurations or test cases are introduced.

---

## 4. Confirmed WP01 architecture decisions

All ten WP01 decisions have been confirmed.

| WP | Decision area | Selected option | Confirmed architecture |
|---|---|---|---|
| WP01.1 | Compute architecture | A | Sequential MAC |
| WP01.2 | Memory architecture | C | Streaming line buffers without full-frame buffer |
| WP01.3 | Arithmetic architecture | C | Generic configurable arithmetic with synthesis-time optimization |
| WP01.4 | Configuration architecture | A | JSON master + generated Verilog header |
| WP01.5 | Module interfaces | A | Synchronous valid/ready interfaces |
| WP01.6 | Memory addressing | C | Configurable addressing order |
| WP01.7 | Controller architecture | C | Hierarchical controller |
| WP01.8 | Verification strategy | C | Full verification framework |
| WP01.9 | Extension strategy | B | Extension-aware architecture |
| WP01.10 | Documentation strategy | C | Complete design package |

### 4.1 Optimization policy

The initial architecture decisions are locked for the first implementation baseline, but remain reviewable after engineering evidence is collected.

A change to the architecture must be supported by measurable evidence, including:

- Functional correctness.
- LUT utilization.
- Flip-flop utilization.
- DSP utilization.
- Maximum achievable clock frequency.
- Timing slack.
- Convolution latency.
- Sustained throughput.
- Resource and timing trade-offs.

For example, a partially parallel MAC may be evaluated later, but it should not replace the sequential MAC merely because it appears faster on paper.

Any architecture change must be documented with its reason, expected benefit, measured result, and compatibility impact.

---

## 5. WP01.1: Sequential MAC architecture

**Decision: A: Sequential MAC**

The initial convolution engine will use one reusable multiply-accumulate datapath.

For a 3×3 kernel, the engine processes nine coefficient-pixel products for each output pixel.

The mathematical operation is:

$$
Y(x,y)=\sum_{i=0}^{K_h-1}\sum_{j=0}^{K_w-1}
X(x+j,y+i)\cdot K(i,j)
$$

The hardware reuses the MAC unit across the kernel positions.

### 5.1 Expected datapath

```text
Window Pixel
     |
     v
Unsigned Pixel Extension
     |
     v
Multiplier <--- Kernel Coefficient
     |
     v
Accumulator
     |
     v
Output Register
```

The datapath must support configurable kernel dimensions and arithmetic widths.

### 5.2 Why sequential MAC

Advantages:

- Lower initial resource usage.
- One reusable arithmetic datapath.
- Easier functional verification.
- Easier comparison with the Python reference.
- Suitable as a baseline for the Cmod S7-25 resource budget.

Trade-off:

- More processing cycles per output pixel than a fully parallel architecture.

The first implementation prioritizes correctness, resource efficiency, and configurability over maximum throughput.

---

## 6. WP01.2: Streaming line-buffer memory architecture

**Decision: C: Streaming line buffers without full-frame buffer**

The input image will be processed as a pixel stream.

For a 3×3 convolution, the initial implementation requires two stored image rows plus the current incoming row to construct a 3×3 sliding window.

```text
Incoming Pixel Stream
        |
        v
  Line Buffer 0
        |
        v
  Line Buffer 1
        |
        v
  Sliding Window Registers
        |
        v
     MAC Engine
```

The design must not require a complete input-frame memory as its default architecture.

### 6.1 Generalization

The memory architecture should be parameterized by:

- Input width.
- Input height.
- Kernel width.
- Kernel height.
- Pixel width.
- Number of channels.
- Addressing order.

For a general kernel height $K_h$, the line-buffer storage requirement should scale with the number of preceding rows needed to construct the window.

For a single-channel input with pixel width $B_p$, the approximate line-buffer storage is:

$$
M_{line}=(K_h-1)\times W_{in}\times B_p
$$

This excludes window registers and control state.

### 6.2 Important distinction

The line buffers store the rows needed for the current convolution window. They are not a full-frame input buffer.

Output feature storage is a separate architectural concern and must not be confused with input line-buffer storage.

---

## 7. WP01.3: Generic configurable arithmetic

**Decision: C: Generic configurable arithmetic with synthesis-time optimization**

The arithmetic implementation must remain generic while allowing synthesis-time optimization for known configurations.

Required configuration parameters include:

- Pixel width.
- Pixel signedness.
- Coefficient width.
- Coefficient signedness.
- Accumulator width.
- Accumulator signedness.
- Output width and format.
- Rounding mode.
- Overflow behavior.

### 7.1 Signedness

Input pixels are unsigned by default.

Before multiplication, the pixel must be extended correctly. A pixel value must not accidentally be interpreted as a negative number because of an incorrect signed declaration or extension.

Kernel coefficients are signed.

The multiplication result and accumulator must preserve the intended signed arithmetic.

### 7.2 Synthesis-time optimization

The implementation may optimize constant coefficients during synthesis.

For example:

- Multiplication by zero may be removed.
- Multiplication by one may become a direct connection.
- Multiplication by negative one may become a negation.
- Multiplication by powers of two may be implemented using shifts where arithmetic equivalence is preserved.

These optimizations must not change the configured mathematical result.

### 7.3 Initial arithmetic contract

| Property | Initial value |
|---|---|
| Pixel representation | Unsigned |
| Pixel width | 8 bits |
| Coefficient representation | Signed |
| Coefficient width | 8 bits |
| Accumulator representation | Signed |
| Accumulator width | 32 bits |
| Output representation | Signed INT32 |
| Rounding | None |
| Overflow | Wrap |
| Activation | None |

The initial PH4 output format remains signed INT32 for compatibility with the PH3 reference contract.

A narrower internal accumulator may be considered only after range analysis and verification. Such optimization must preserve the external output contract unless a separate, documented interface revision is approved.

---

## 8. WP01.4: JSON master configuration architecture

**Decision: A: JSON master + generated Verilog header**

This is the central configuration decision.

The JSON file is the single source of truth for PH4 and subsequent phases.

Canonical path:

```text
projects/4_dxl_tinycnn/config/dxl_tinycnn.json
```

Generated RTL configuration:

```text
projects/4_dxl_tinycnn/rtl/common/generated/dxl_tinycnn_config.vh
```

Configuration generator:

```text
projects/4_dxl_tinycnn/config/config_tools.py
```

### 8.1 Configuration flow

```text
                 dxl_tinycnn.json
                 MASTER CONFIG
                       |
                       v
                Config Validator
                       |
                       v
                Config Generator
                       |
                       v
          dxl_tinycnn_config.vh
             GENERATED HEADER
                       |
          +------------+------------+
          |            |            |
          v            v            v
       Memory       Compute      Controller
       Modules       Modules       Modules
          |            |            |
          +------------+------------+
                       |
                       v
                 Convolution Top
```

The RTL must not independently define conflicting copies of configuration values.

The generated header is a derived artifact. It must never become the authoritative configuration source.

### 8.2 Responsibilities

**JSON master**

- Stores the active hardware and image configuration.
- Stores supported input profiles.
- Stores convolution parameters.
- Stores arithmetic behavior.
- Stores transport settings.
- Stores execution settings.
- Defines the configuration used by host-side reference generation and RTL generation.

**Configuration validator**

- Checks required fields.
- Checks data types.
- Checks legal dimensions and widths.
- Checks kernel dimensions against coefficient-array dimensions.
- Checks that active profile dimensions match the selected profile.
- Checks that stride and padding are valid.
- Checks that output dimensions are positive.
- Checks that arithmetic widths are valid.
- Checks that output representation matches the expected serialization format.

**Configuration generator**

- Converts validated JSON settings into Verilog parameters or macro definitions.
- Generates the header in a deterministic manner.
- Does not manually modify RTL source files to change image dimensions.
- Should report the active configuration and generation result.

**Generated Verilog header**

- Contains only values derived from the JSON.
- Is reproducible from the master configuration.
- Must be regenerated after configuration changes.
- Must not be edited manually.

### 8.3 Input profiles

PH4 must support the agreed 16×16 and 32×32 input profiles.

The configuration should have one active profile at a time. The active profile controls the generated RTL configuration.

The current active profile is `lsi_level2_3`, which resolves to 32×32. The JSON also defines `test` at 16×16, `lsi_level0` at 3×3, and `extended` at 64×64. These profiles are configuration choices. Their presence does not mean every profile has been validated in RTL.

The design must not require manual editing of multiple RTL modules when switching between these profiles.

### 8.4 Configuration compatibility

The current generator is located at `config/config_tools.py`. It resolves the selected profile into `image.input_width` and `image.input_height` before validation and header generation.

The current JSON keeps the profile dimensions under `image.profiles`. The top-level input dimensions remain present as fallback values, but the selected profile is authoritative when profile resolution runs.

The generator builds a curated set of RTL macros. It exports active image dimensions, convolution dimensions and coefficients, output dimensions, clock frequency, and UART baud rate. It does not export every JSON field as a Verilog macro. Host-only settings remain in the JSON for host-side tools.

The generated header currently reflects the active 32×32 profile. The repository contains both the JSON source and generated header. The generator should still be run with its check mode in the local environment before treating the files as reproducibly verified.

---

## 9. WP01.5: Synchronous valid/ready interfaces

**Decision: A: Synchronous valid/ready interfaces**

Major datapath and data-transfer modules will use synchronous valid/ready interfaces.

A transfer occurs only when:

$$
transfer = valid \land ready
$$

### 9.1 Interface behavior

- `valid` indicates that the source presents valid data.
- `ready` indicates that the destination can accept data.
- A transfer occurs on a clock edge when both are asserted.
- If `valid=1` and `ready=0`, the source must keep its payload stable.
- The destination must not consume data when `valid=0`.

### 9.2 Example interface

```verilog
input  wire        clk.
input  wire        rst.

input  wire        in_valid.
output wire        in_ready.
input  wire [7:0]  in_data.

output wire        out_valid.
input  wire        out_ready.
output wire [31:0] out_data.
```

Actual payload widths must be derived from the generated configuration where practical.

### 9.3 Interface consistency

The convention should be used consistently across:

- Pixel input.
- Window generator output.
- MAC input.
- MAC output.
- Feature output.
- Controller-to-datapath control boundaries where streaming handshakes are appropriate.

Not every internal control signal must be converted into a streaming interface. The valid/ready convention applies to data-transfer boundaries.

---

## 10. WP01.6: Configurable memory addressing

**Decision: C: Configurable addressing order**

The architecture must not hard-code row-major addressing throughout the design.

The initial configuration uses row-major ordering to preserve compatibility with PH3.

The architecture should make the addressing convention explicit and centrally configurable.

### 10.1 Initial supported convention

```text
Row 0: pixel 0, pixel 1, pixel 2, ..
Row 1: pixel 0, pixel 1, pixel 2, ..
Row 2: pixel 0, pixel 1, pixel 2, ..
```

The first pixel in the stream corresponds to the top-left pixel of the image.

### 10.2 Design requirement

The memory and window-generation modules must use a clearly defined mapping between:

- Input stream position.
- Image row and column.
- Line-buffer location.
- Sliding-window position.
- Output feature-map position.

The initial implementation must support row-major operation correctly.

Additional addressing conventions should be added only when required and verified. The existence of a configurable field does not mean every possible addressing convention must be implemented in PH4.

---

## 11. WP01.7: Hierarchical controller

**Decision: C: Hierarchical controller**

The controller architecture will use a hierarchy rather than one monolithic FSM or unrelated distributed FSMs.

Proposed control hierarchy:

```text
                Top-Level Controller
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
         Input FSM    Compute FSM  Output FSM
             |           |           |
             v           v           v
         Input Flow   MAC Control  Output Flow
```

The exact number and division of FSMs may be refined during implementation.

Responsibilities should remain separated:

- Input control: accepting pixels and managing input progress.
- Window control: tracking valid windows and window positions.
- Compute control: scheduling MAC operations.
- Output control: presenting completed output values.
- Top-level control: coordinating module startup, completion, and status.

Avoid unnecessary FSM duplication. Each controller should have a clear ownership boundary.

---

## 12. WP01.8: Full verification framework

**Decision: C: Full verification framework**

Verification must cover more than a single successful simulation.

The PH4 verification framework must compare RTL behavior against the Python reference and golden-vector expectations.

### 12.1 Verification layers

**Layer 1: Unit tests**

Test individual modules:

- Line buffers.
- Window generator.
- MAC datapath.
- Controller.
- Output interface.

**Layer 2: Integration tests**

Test the connected convolution datapath and controller.

**Layer 3: Reference comparison**

Compare RTL output with the Python reference for identical inputs and configurations.

**Layer 4: Configuration tests**

Test multiple input dimensions and relevant arithmetic configurations.

**Layer 5: Boundary tests**

Include:

- All-zero input.
- All-maximum input.
- Horizontal ramp.
- Positive and negative step patterns.
- Existing PH3 golden-vector images.
- Minimum valid dimensions.
- Backpressure and valid/ready stalls.
- Reset behavior.
- Window boundaries.
- Output completion behavior.

### 12.2 Verification requirements

Each test must report:

- Test name.
- Active configuration.
- Expected output.
- Actual output.
- Pass/fail status.
- Relevant mismatch location.
- Relevant simulation or waveform evidence.

A passing simulation must not be described as physical board validation.

Synthesis and implementation reports must be recorded separately from functional simulation results.

---

## 13. WP01.9: Extension-aware architecture

**Decision: B: Extension-aware architecture**

PH4 must leave clean architectural boundaries for later expansion.

However, extension-aware does not mean implementing every future feature now.

The PH4 architecture should avoid unnecessary assumptions that would make future extensions require a complete redesign.

Examples:

- Keep the convolution datapath separate from the UART transport.
- Keep the output feature interface separate from the current echo interface.
- Keep the controller separate from the MAC arithmetic.
- Keep configuration and generated RTL definitions centralized.
- Avoid hard-coding a single image width into unrelated modules.
- Avoid coupling the convolution engine to a specific notebook or host-side script.

### 13.1 PH4 scope

PH4 Track A focuses on the configurable convolution accelerator baseline.

The initial hardware target is a single convolution operation using the configured kernel, with Sobel-X as the initial reference configuration.

### 13.2 PH5 boundary

The following remain future extensions and are not automatically part of PH4:

- UART packet protocol.
- Image transfer directly into compute memory.
- UART feature-map transmission.
- Real-time classification.
- Multi-layer CNN.
- ReLU hardware.
- Pooling hardware.
- Multiple convolution kernels.

### 13.3 PH6 boundary

PH6 remains the future physical demonstration and integration phase.

Its intended scope includes demonstrating the convolution hardware on the physical board and developing the Jupyter workflow to transfer input data and receive the resulting output or classification result.

PH4 must establish the architecture needed for this progression without claiming that the PH6 demonstration already exists.

---

## 14. WP01.10: Complete design package

**Decision: C: Complete design package**

The architecture must be documented as an implementable engineering package.

The deliverables should include:

- Architecture specification.
- Master configuration specification.
- Module responsibility definitions.
- Module interface definitions.
- Datapath description.
- Controller description.
- Memory and addressing description.
- Verification strategy.
- Configuration generation procedure.
- Known limitations.
- Phase boundaries.
- Acceptance criteria.
- Evidence references.

The documentation must distinguish:

1. Confirmed architecture decisions.
2. Planned implementation.
3. Implemented RTL.
4. Simulated and verified behavior.
5. Synthesized and implemented hardware.
6. Physical board validation.

These statuses must not be mixed.

---

## 15. Updated PH4 master JSON configuration

The following is the current PH4 master configuration in the repository.

Canonical file:

```text
config/dxl_tinycnn.json
```

```json
{
  "project": {
    "name": "4_dxl_tinycnn",
    "phase": "D3_PH4",
    "version": "0.2.0"
  },

  "hardware": {
    "board": "Cmod_S7_25",
    "fpga_part": "xc7s25csga225-1",
    "clock_hz": 12000000,
    "uart_baud": 115200
  },

  "image": {
    "active_profile": "lsi_level2_3",

    "profiles": {
      "test": {
        "width": 16,
        "height": 16
      },
      "lsi_level0": {
        "width": 3,
        "height": 3
      },
      "lsi_level2_3": {
        "width": 32,
        "height": 32
      },
      "extended": {
        "width": 64,
        "height": 64
      }
    },

    "input_width": 16,
    "input_height": 16,
    "input_channels": 1,
    "color_mode": "grayscale",
    "pixel_bits": 8,
    "pixel_signed": false,
    "resize_method": "bilinear",
    "pixel_range": [0, 255],
    "normalization": "uint8_0_255",
    "flatten_order": "row_major",
    "input_path": "host/images/sample.png"
  },

  "convolution": {
    "kernel_name": "sobel_x",
    "kernel_width": 3,
    "kernel_height": 3,
    "kernel_coefficients": [
      [-1, 0, 1],
      [-2, 0, 2],
      [-1, 0, 1]
    ],
    "stride": 1,
    "padding": 0,
    "coefficient_bits": 8,
    "coefficient_signed": true,
    "accumulator_bits": 32,
    "accumulator_signed": true,
    "output_bits": 32,
    "output_format": "signed_int32"
  },

  "arithmetic": {
    "rounding": "none",
    "overflow": "wrap",
    "activation": "none"
  },

  "memory": {
    "architecture": "streaming_line_buffer",
    "full_frame_buffer": false,
    "line_buffer_count": 2,
    "window_registers": true,
    "input_storage": "distributed_or_register",
    "output_storage": "separate",
    "addressing_order": "row_major"
  },

  "compute": {
    "architecture": "sequential_mac",
    "parallel_multipliers": 1,
    "reuse_mac": true,
    "coefficient_optimization": true
  },

  "control": {
    "architecture": "hierarchical_fsm",
    "interface": "valid_ready",
    "synchronous_reset": true
  },

  "transport": {
    "protocol": "uart",
    "mode": "raw",
    "data_bits": 8,
    "stop_bits": 1,
    "parity": "none",
    "byte_order": "little_endian",
    "payload_order": "row_major",
    "include_header": false,
    "include_checksum": false,
    "serial_port": null,
    "timeout": 3.0,
    "write_timeout": 3.0,
    "chunk_size": 64
  },

  "execution": {
    "mode": "python_reference",
    "generate_visualizations": true,
    "save_intermediate_layers": true,
    "enable_classification": false
  }
}
```

### 15.1 Configuration notes

**Project identity**

New PH4 artifacts use `4_dxl_tinycnn` and phase `D3_PH4`. The version is advanced to `0.2.0` as a configuration baseline revision.

**Image profiles**

The two supported profiles are explicitly defined:

- `test` (16×16)
- `lsi_level0` (3×3)
- `lsi_level2_3` (32×32)
- `extended` (64×64)

The generator resolves the active profile into `image.input_width` and `image.input_height` before validation and RTL generation. The checked-in fallback values are currently 16×16, while the selected profile and generated header are 32×32. This is expected because the profile resolver replaces the fallback dimensions at runtime.

**Memory, compute, and control**

These new sections make the WP01 decisions machine-readable:

- `memory.architecture`
- `compute.architecture`
- `control.architecture`

They describe the intended architecture. They do not prove that the corresponding RTL has been implemented.

**Transport**

The UART settings are retained. PH4 must not silently reinterpret the existing raw UART echo transport as a complete image-packet protocol.

**Execution**

`python_reference` is retained as the initial execution mode because the Python reference remains the trusted mathematical oracle. The RTL accelerator is developed and verified against it. A later execution-mode change should be explicit and implemented in the host tooling.

### 15.2 Configuration validation rules

WP02 must implement at least the following checks:

1. `project.name`, `project.phase`, and `project.version` must exist.
2. The active image profile must exist in `image.profiles`.
3. Resolved image dimensions must match the selected profile.
4. Image dimensions must be positive integers.
5. Pixel width must be a positive integer.
6. Kernel dimensions must match the coefficient-array dimensions.
7. Kernel coefficients must fit the configured signed coefficient width.
8. Stride must be positive.
9. Padding must be non-negative and supported by the implementation.
10. Accumulator width must be sufficient for the selected arithmetic contract.
11. Output dimensions must be positive.
12. The addressing order must be recognized.
13. The selected memory and compute architectures must be supported by the generator.
14. The generated header must be reproducible from the same JSON input.

For valid convolution with numeric zero padding:

$$
W_{out} =
\left\lfloor
\frac{W_{in}+2P-K_w}{S}
\right\rfloor+1
$$

$$
H_{out} =
\left\lfloor
\frac{H_{in}+2P-K_h}{S}
\right\rfloor+1
$$

The generator must use the same dimension calculation as the Python reference.

---

## 16. Proposed RTL module architecture

The `compute`, `control`, `convolution`, and `memory` directories are present, but the current repository snapshot does not yet contain the planned PH4 RTL modules in those directories. The existing RTL currently includes the UART communication modules, FIFO, and UART echo top-level designs.

Proposed module responsibilities:

| Directory | Proposed module | Responsibility |
|---|---|---|
| `rtl/memory/` | `line_buffer.v` | Store preceding image rows |
| `rtl/memory/` | `window_registers.v` | Maintain the active convolution window |
| `rtl/convolution/` | `window_generator.v` | Produce valid sliding windows |
| `rtl/compute/` | `mac_unit.v` | Multiply and accumulate |
| `rtl/compute/` | `convolution_engine.v` | Schedule kernel operations |
| `rtl/control/` | `input_controller.v` | Manage incoming pixel flow |
| `rtl/control/` | `compute_controller.v` | Manage MAC execution |
| `rtl/control/` | `output_controller.v` | Manage output flow |
| `rtl/control/` | `top_controller.v` | Coordinate the accelerator |
| `rtl/top/` | `convolution_top.v` | Integrate the convolution system |

These are proposed logical responsibilities. Exact module names and boundaries may be refined during implementation, but the architecture must retain the separation of concerns.

### 16.1 Top-level conceptual flow

```text
Pixel Input Interface
        |
        v
Input Controller
        |
        v
Streaming Line Buffers
        |
        v
Sliding Window Generator
        |
        v
Sequential MAC Engine
        |
        v
Output Controller
        |
        v
Feature Output Interface
```

UART communication should remain a separate transport subsystem.

---

## 17. PH4 implementation roadmap

The confirmed PH4 Track A work-package sequence is:

| Work package | Main responsibility | Expected outcome |
|---|---|---|
| WP00 | PH3 inheritance and project audit | Verified starting baseline |
| WP01 | Architecture specification | This document |
| WP02 | Configuration compiler | Profile resolution, validation, and JSON-to-Verilog header generation |
| WP03 | Image memory | Configurable line-buffer storage |
| WP04 | Window generator | Correct sliding-window generation |
| WP05 | MAC engine | Sequential configurable MAC |
| WP06 | Controller | Coordinated accelerator operation |
| WP07 | Feature output memory/interface | Correct output feature handling |
| WP08 | Golden-vector verification | RTL/reference equivalence |
| WP09 | Synthesis and timing | FPGA implementation evidence |

WP01 defines the architecture and interfaces that subsequent work packages must implement.

WP02 now has a configuration compiler at `config/config_tools.py`, a master JSON file, and a generated Verilog header in the repository. The checked-in artifacts are consistent with the selected 32×32 profile by inspection. A local `--check` run is still required to verify reproducibility.

WP03 is the next hardware implementation step. It must implement the line-buffer storage according to the memory and interface contracts defined here. WP04 then builds the sliding-window generator on top of that storage.

---

## 18. ML training and PH4 Track A relationship

The agreed ML training schedule is **parallel**.

The ML experimentation workflow may proceed alongside the hardware implementation, but it must remain logically separate from the PH4 Track A convolution engine.

The current Sobel-X hardware baseline is a deterministic convolution operation, not a trained CNN classifier.

Pretrained models may be used as software research baselines where licensing, architecture, and deployment constraints permit. They must not be confused with the current hardware implementation.

The hardware configuration must describe the actual accelerator configuration. Model training settings, datasets, model weights, and training checkpoints should not be mixed into the RTL hardware configuration unless a specific hardware parameter genuinely depends on them.

---

## 19. Acceptance criteria for WP01

WP01 is considered complete when:

- [x] WP01.1 Sequential MAC confirmed.
- [x] WP01.2 Streaming line buffers confirmed.
- [x] WP01.3 Generic configurable arithmetic confirmed.
- [x] WP01.4 JSON master plus generated Verilog header confirmed.
- [x] WP01.5 Synchronous valid/ready interfaces confirmed.
- [x] WP01.6 Configurable addressing order confirmed.
- [x] WP01.7 Hierarchical controller confirmed.
- [x] WP01.8 Full verification framework confirmed.
- [x] WP01.9 Extension-aware architecture confirmed.
- [x] WP01.10 Complete design package confirmed.
- [x] Optimization policy confirmed.
- [x] PH5 and PH6 boundaries documented.
- [x] Current project directory reflected in the document.
- [x] PH4-onward master configuration baseline proposed.

The following are implementation tasks, not WP01 completion requirements:

- [ ] Update `config/dxl_tinycnn.json` in the repository.
- [ ] Update `config/config_tools.py` for the PH4 schema.
- [ ] Generate the PH4 Verilog header.
- [ ] Verify generated-header consistency.
- [ ] Implement the RTL modules.
- [ ] Run simulation and synthesis.

---

## 20. Repository implementation snapshot

The repository currently contains the PH4 master JSON, the configuration compiler, and the generated Verilog header. The selected profile is `lsi_level2_3` at 32×32. The generated header defines a 30×30 output for the configured 3×3 kernel with stride 1 and no padding.

The PH4 RTL implementation is not yet present in the planned compute, control, convolution, and memory module directories. The current top-level hardware files are still the UART echo designs. The UART path is a transport test and must not be described as a convolution datapath.

This snapshot is based on the files available in the repository when this document was updated. It does not replace local simulation, synthesis, or generator checks.

## 21. Known limitations and decisions deferred

The following details must be resolved during implementation rather than silently assumed:

1. Exact RAM inference strategy for the line buffers.
2. Exact internal accumulator width after range analysis.
3. Exact MAC cycle schedule and window traversal timing.
4. Exact controller FSM state encoding.
5. Exact handling of stalls between line buffers, MAC, and output.
6. Exact reset behavior and recovery from incomplete input streams.
7. Exact output buffering depth.
8. Exact supported addressing modes beyond row-major.
9. Exact synthesis-time optimization behavior for coefficient constants.
10. Exact timing and resource targets after the first implementation baseline.

The architecture should remain sufficiently generic to support measured improvements without making the first implementation unnecessarily complicated.

---

## 22. Final architecture statement

DebXel D3 PH4 Track A will implement a configurable, streaming convolution accelerator for the Cmod S7-25 FPGA.

The initial architecture uses:

- A sequential MAC datapath.
- Streaming line buffers without a full-frame input buffer.
- Generic configurable arithmetic with synthesis-time optimization.
- A JSON master configuration that generates the Verilog configuration header.
- Synchronous valid/ready data interfaces.
- Configurable addressing order, with row-major as the initial convention.
- A hierarchical controller.
- A full verification framework based on the Python reference and golden vectors.
- Extension-aware module boundaries.
- A complete design and verification document package.

The current image profiles are 16×16, 3×3, 32×32, and 64×64. The active profile is `lsi_level2_3` at 32×32.

The PH3 reference implementation and evidence remain preserved. PH4 is responsible for turning the established mathematical operation into a verified hardware datapath.

**WP01 architecture decisions are confirmed. WP02 configuration artifacts are present in the repository. The next hardware work package is WP03, which implements the line buffer.**
