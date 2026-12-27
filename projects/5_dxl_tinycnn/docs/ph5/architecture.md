# DebXel D3 — PH5 Architecture and Engineering Plan

**Project:** DXL TinyCNN  
**Workspace:** DebXel  
**Branch:** `dec/bw1/d3/ph5`  
**Project directory:** `projects/5_dxl_tinycnn/`  
**Documentation:** `docs/ph5/architecture.md`  
**Target hardware:** Digilent Cmod S7-25  
**FPGA:** Xilinx Spartan-7 XC7S25 (`xc7s25csga225-1`)  
**Toolchain:** AMD Vivado 2025.2  
**Target competition:** LSI Design Contest 2027 — Level 2  
**Architecture milestone:** Configurable Multilayer CNN Inference Accelerator  
**Status:** Architecture proposal / implementation plan

---

# 1. Executive Summary

## 1.1 PH5 mission

PH4 established a functioning single-layer convolution accelerator on the Cmod S7-25 FPGA.

The current implementation supports:

- UART communication.
- Image-frame reception.
- Streaming convolution window generation.
- Signed MAC computation.
- External coefficient ROM interface.
- Output buffering.
- Convolution result transmission.
- Python reference comparison.
- Integrated RTL simulation.
- FPGA bitstream generation and physical testing.

PH5 moves beyond isolated convolution.

The objective is to build a small but functional CNN inference accelerator capable of recognizing actual image categories.

The intended classification demonstration is:

**Input image → CNN inference → predicted class**

Example:

| Input | Expected prediction |
|---|---|
| Cat image | Cat |
| Dog image | Dog |
| Deer image | Deer |
| Horse image | Horse |

The initial classification target uses the four classes associated with the LSI project:

1. Cat
2. Dog
3. Deer
4. Horse

The final architecture should not be permanently restricted to these four classes.

The number of classes, input dimensions, channels, convolution layers, kernel dimensions, feature-map dimensions, numerical precision, and model coefficients must be configurable.

## 1.2 Main engineering objectives

PH5 has six primary objectives:

1. Develop a software CNN training and inference reference.
2. Establish a configurable CNN architecture and model format.
3. Expand the FPGA from single-layer convolution into multilayer inference.
4. Implement activation, pooling, intermediate feature-map storage, and classification.
5. Compare software and FPGA predictions numerically.
6. Establish a reproducible host-to-FPGA inference interface.

The central research question is:

**Can a resource-constrained Spartan-7 FPGA reproduce the inference results of an independently verified software CNN using fixed-point arithmetic?**

This is the primary technical objective.

## 1.3 Development philosophy

The project will maintain three independent but connected development tracks.

| Track | Responsibility | Main result |
|---|---|---|
| Track A | FPGA hardware | CNN inference accelerator |
| Track B | Software ML | Training, reference inference, model export |
| Track C | Hardware/software integration | Model loading, input transfer, output verification |

The three tracks will progress in parallel.

The software model must not depend on the FPGA implementation, and the FPGA must not depend on Python to perform its actual inference calculations.

Python is responsible for preparing the model, supplying inputs, and verifying results.

The FPGA is responsible for executing the inference computation.

---

# 2. PH4 Inheritance and Current Baseline

PH5 must preserve the successful PH4 implementation.

## 2.1 Existing hardware baseline

PH4 project:

`projects/4_dxl_tinycnn/`

Target device:

`xc7s25csga225-1`

Existing architecture:

```text
UART RX
   |
Input Frame Handling
   |
Streaming Line Buffer
   |
Convolution Window Generator
   |
MAC Datapath
   |
Convolution Controller
   |
Output FIFO
   |
UART TX
```

The existing design has demonstrated:

- Parameterized convolution windows.
- Signed coefficient multiplication.
- Multi-beat accumulation.
- Overflow detection.
- Output backpressure.
- External coefficient ROM access.
- Integrated UART-to-convolution-to-UART simulation.
- 900 verified convolution results for a 32×32 input with a 3×3 kernel.
- Successful implementation and bitstream generation.
- Physical board testing.

The 32×32 and 64×64 notebooks should both remain available.

The 64×64 notebook is the preferred host-side development baseline, while the 32×32 notebook remains a regression reference.

## 2.2 PH4 components to preserve

| Component | PH5 treatment |
|---|---|
| UART RX | Reuse |
| UART TX | Reuse |
| Streaming line buffer | Reuse and generalize |
| MAC datapath | Reuse and extend |
| Convolution controller | Preserve as reference; extend orchestration |
| Coefficient ROM interface | Extend for model weights |
| Output FIFO | Reuse where appropriate |
| Configuration infrastructure | Extend |
| Python convolution reference | Preserve as numerical baseline |
| Existing golden vectors | Preserve as regression tests |

PH5 must not unnecessarily rewrite verified PH4 functionality.

A new implementation should be introduced only when a clear architectural requirement justifies it.

## 2.3 Important distinction

PH4 is a single-layer convolution accelerator.

PH5 is intended to become a multilayer CNN inference accelerator.

A multilayer CNN requires more than repeatedly executing the existing convolution engine.

It needs:

- Multiple feature-map buffers.
- Layer-to-layer scheduling.
- Weight and bias management.
- Activation functions.
- Pooling.
- Channel management.
- Intermediate data representation.
- Final classification logic.

These are the central PH5 engineering challenges.

---

# 3. System-Level Architecture

## 3.1 Proposed architecture

The target system is divided into five major subsystems.

```text
                  HOST COMPUTER
                       |
             Python / Jupyter Notebook
                       |
          +------------+------------+
          |                         |
      Input Image               CNN Model
          |                         |
    Preprocessing              Model Export
          |                         |
    Pixel Quantization       Weight Quantization
          |                         |
    Input Serialization       Model Parameters
          |                         |
          +------------+------------+
                       |
                  UART Interface
                       |
                 FPGA SYSTEM
                       |
                Packet Controller
                       |
             Input / Model Manager
                       |
              CNN Layer Scheduler
                       |
          +------------+------------+
          |                         |
     Feature Memory             Weight Memory
          |                         |
          +------------+------------+
                       |
               CNN COMPUTE ENGINE
                       |
              Convolution Engine
                       |
                  MAC Array
                       |
                Bias Addition
                       |
                  ReLU Unit
                       |
                Pooling Engine
                       |
             Intermediate Feature
                       |
              Next CNN Layer
                       |
                Final Classifier
                       |
                Argmax Engine
                       |
                Classification Result
                       |
                 Output FIFO
                       |
                   UART TX
                       |
                 HOST COMPUTER
                       |
             Prediction Reconstruction
                       |
             Software Comparison
                       |
             Accuracy / Latency Report
```

This is the target PH5 logical architecture. Implementation will be incremental, not a requirement to build all blocks simultaneously.

## 3.2 Architectural separation

Each subsystem should have a clearly defined interface.

| Subsystem | Main responsibility |
|---|---|
| Communication | Receive and transmit packets |
| Configuration | Define hardware and model parameters |
| Input manager | Receive and validate input images |
| Weight manager | Provide model coefficients |
| Layer scheduler | Control layer execution |
| Feature memory | Store intermediate activations |
| Convolution engine | Execute convolution |
| Activation engine | Apply ReLU |
| Pooling engine | Reduce spatial dimensions |
| Classifier | Generate class scores |
| Argmax | Select predicted class |
| Output manager | Package results |

This separation is important for future architectural changes.

For example, the same MAC engine should ideally support multiple convolution layers without requiring an entirely new hardware implementation for each layer.

---

# 4. Master Configuration Architecture

**This is one of the most important PH5 design requirements.**

We must not scatter configuration values throughout notebooks, Python scripts, RTL modules, testbenches, and Vivado scripts.

Instead, PH5 will use a centralized configuration system.

## 4.1 Single source of truth

The authoritative configuration will be:

`config/dxl_tinycnn.json`

All configuration-dependent components must derive their settings from this file or from artifacts generated from it.

```text
                 dxl_tinycnn.json
                  MASTER CONFIG
                        |
              Configuration Validator
                        |
               Configuration Compiler
                        |
         +--------------+--------------+
         |              |              |
    Python Config   RTL Header     Testbench Config
         |              |              |
    ML Pipeline     Verilog RTL    Verification
         |              |              |
    Model Export    Vivado Build   Regression Tests
```

No individual subsystem should silently introduce a conflicting configuration.

## 4.2 Proposed master configuration

The following is the initial PH5 configuration schema and baseline proposal.

Values are starting points, not all final hardware commitments.

```json
{
  "project": {
    "name": "dxl_tinycnn",
    "phase": "ph5",
    "version": "0.1.0",
    "target": "lsi_level2"
  },

  "hardware": {
    "board": "cmod_s7_25",
    "fpga_part": "xc7s25csga225-1",
    "clock_hz": 12000000,
    "uart": {
      "baudrate": 115200,
      "data_bits": 8,
      "stop_bits": 1
    }
  },

  "input": {
    "width": 64,
    "height": 64,
    "channels": 1,
    "color_format": "grayscale",
    "pixel_format": "uint8",
    "resize_method": "bilinear",
    "serialization": "row_major"
  },

  "model": {
    "name": "dxl_tinycnn_classifier",
    "num_classes": 4,
    "class_names": [
      "cat",
      "dog",
      "deer",
      "horse"
    ],
    "input_layout": "HWC",
    "architecture": "configurable_cnn"
  },

  "quantization": {
    "input_bits": 8,
    "weight_bits": 8,
    "bias_bits": 32,
    "activation_bits": 16,
    "accumulator_bits": 32,
    "fractional_bits": 7,
    "rounding": "round_to_nearest",
    "overflow": "saturate"
  },

  "cnn": {
    "num_layers": 3,
    "layers": [
      {
        "name": "conv1",
        "type": "conv2d",
        "in_channels": 1,
        "out_channels": 4,
        "kernel_h": 3,
        "kernel_w": 3,
        "stride": 1,
        "padding": 1,
        "activation": "relu",
        "pooling": {
          "type": "max",
          "kernel": 2,
          "stride": 2
        }
      },
      {
        "name": "conv2",
        "type": "conv2d",
        "in_channels": 4,
        "out_channels": 8,
        "kernel_h": 3,
        "kernel_w": 3,
        "stride": 1,
        "padding": 1,
        "activation": "relu",
        "pooling": {
          "type": "max",
          "kernel": 2,
          "stride": 2
        }
      },
      {
        "name": "classifier",
        "type": "fully_connected",
        "in_features": 512,
        "out_features": 4,
        "activation": "none"
      }
    ]
  },

  "memory": {
    "input_buffer": "bram_or_distributed_ram",
    "feature_buffer": "bram_or_distributed_ram",
    "weight_storage": "bram_or_distributed_ram",
    "output_buffer": "fifo",
    "double_buffering": false
  },

  "communication": {
    "packet_protocol": true,
    "image_transfer": true,
    "weight_transfer": true,
    "classification_result": true
  },

  "verification": {
    "software_reference": true,
    "golden_vectors": true,
    "compare_intermediate_layers": true,
    "compare_final_prediction": true,
    "maximum_absolute_error": 1
  }
}
```

**Important:** The example architecture must be validated before implementation.

For example, its fully connected layer dimensions must be calculated from the actual feature-map geometry. The example's 512 input features are not yet an approved derived value.

The configuration compiler must reject inconsistent dimensions rather than silently accepting them.

## 4.3 Configuration rules

The following rules are mandatory:

1. JSON is the master source of truth.
2. Generated Verilog headers must never be manually edited.
3. Python must load the master JSON rather than duplicating configuration constants.
4. Testbenches must use the same configuration.
5. Vivado build scripts must use the generated configuration.
6. Model dimensions must be validated against the hardware configuration.
7. Unsupported configurations must fail before synthesis.
8. Every experiment must record the configuration version and model version.

## 4.4 Derived parameters

The configuration compiler must calculate dependent parameters automatically.

For a valid convolution:

\[
H_{out} =
\left\lfloor
\frac{H_{in}+2P_h-K_h}{S_h}
\right\rfloor+1
\]

\[
W_{out} =
\left\lfloor
\frac{W_{in}+2P_w-K_w}{S_w}
\right\rfloor+1
\]

For each convolution layer:

\[
N_{MAC} =
H_{out}W_{out}C_{out}K_hK_wC_{in}
\]

The compiler must also calculate:

- Output feature-map dimensions.
- Number of feature-map elements.
- Weight count.
- Bias count.
- Buffer capacity.
- Address widths.
- Packet lengths.
- Required accumulator widths.
- Fully connected input dimensions.
- Total model parameter count.

This makes input dimensions and model architecture adjustable without manually rewriting the entire project.

## 4.5 Configuration change example

Suppose we change:

```json
"input": {
  "width": 32,
  "height": 32,
  "channels": 1
}
```

The system should automatically recalculate the dimensions of every subsequent layer.

The following must update accordingly:

- Python input preprocessing.
- Input payload size.
- Feature-map dimensions.
- Buffer addresses.
- Controller iteration counts.
- Output dimensions.
- Testbench expected counts.
- Memory allocation.
- Model compatibility checks.

The same principle applies to changing the input to 64×64 or changing the number of output classes.

**A configuration change should not require editing dozens of unrelated source files.**

However, not every theoretical configuration will necessarily fit the FPGA. Resource and architecture constraints must be validated separately.

---

# 5. Software Machine Learning Architecture

The ML training workflow will be developed in parallel with FPGA implementation.

It is not a PH6-only activity.

PH5 needs a software model early because the FPGA requires a trustworthy reference for its inference results.

## 5.1 Development stages

```text
Dataset
   |
Dataset Inspection
   |
Preprocessing
   |
Software CNN Architecture
   |
Model Training
   |
Validation
   |
Software Evaluation
   |
Model Export
   |
Quantization
   |
Fixed-Point Reference
   |
FPGA Weight / Bias Files
```

The software pipeline will use Python and PyTorch as the initial development framework.

The model should remain small enough to be a realistic target for the XC7S25.

## 5.2 Dataset

The initial classification problem contains:

- Cat.
- Dog.
- Deer.
- Horse.

A suitable public dataset may be used for initial experiments, including CIFAR-10 for cat, dog, and deer, with an additional appropriately licensed horse dataset.

However, these sources must not be treated as an automatically balanced or semantically identical dataset.

Before training, we must establish:

- Dataset provenance.
- License and usage conditions.
- Class definitions.
- Number of images per class.
- Training/validation/test separation.
- Image resolution.
- Class balance.
- Preprocessing consistency.

The four classes should use a consistent image representation.

A four-class dataset is the initial target, not a permanent hardware limitation.

## 5.3 Training strategy

The development will use two model paths.

### Path A — Pretrained model adaptation

Use a suitable pretrained model or pretrained feature extractor to accelerate early experimentation.

Potential approaches:

- Transfer learning from a small image classification model.
- A lightweight CNN pretrained on a compatible dataset.
- A small model initialized from publicly available weights.

This approach is intended to shorten the learning and experimentation cycle.

It is not guaranteed that arbitrary internet models will fit the FPGA.

The selected model must have an architecture that we can map to the supported hardware operations.

### Path B — Custom CNN training

Develop an independent CNN training implementation.

This will become the long-term learning and experimentation path.

The custom model will allow us to control:

- Number of convolution layers.
- Kernel dimensions.
- Channel counts.
- Pooling.
- Activation functions.
- Fully connected layers.
- Parameter count.
- Quantization.
- Hardware compatibility.

### Recommended sequence

1. Establish a simple custom CNN baseline.
2. Train and evaluate it in PyTorch.
3. Investigate suitable pretrained models in parallel.
4. Compare accuracy, parameter count, and computational complexity.
5. Select a hardware-compatible architecture.
6. Export the chosen model.
7. Quantize the model.
8. Validate fixed-point inference in software.
9. Map its operations into FPGA hardware.

A pretrained model is a starting point, not a shortcut around hardware architecture.

For example, a pretrained MobileNet model cannot automatically execute on our current RTL. Its depthwise convolution, channel dimensions, normalization, activation, and other operations would need compatible hardware support.

## 5.4 Software inference baseline

The software model must produce:

- Class logits.
- Softmax probabilities for reporting.
- Predicted class index.
- Predicted class label.
- Model execution time.
- Model parameter count.
- Accuracy metrics.

Example:

```text
Input image: sample_dog.png

Software prediction:
    Cat:   0.04
    Dog:   0.91
    Deer:  0.03
    Horse: 0.02

Predicted class: DOG
Confidence: 91%
```

The exact values above are illustrative.

The FPGA should eventually produce the same class index from the same quantized model and input.

It does not necessarily need to calculate the same floating-point probabilities.

---

# 6. Fixed-Point Numerical Architecture

A major PH5 challenge is translating trained floating-point parameters into hardware-compatible arithmetic.

## 6.1 Numerical pipeline

```text
PyTorch Floating-Point Model
           |
       Weight Export
           |
     Quantization
           |
   Integer Parameters
           |
    Fixed-Point Python
           |
   Numerical Verification
           |
    FPGA RTL Mapping
```

The hardware and fixed-point software reference must implement the same numerical contract.

## 6.2 Initial numerical format

The following is the starting proposal:

| Data | Initial format |
|---|---|
| Input image | Unsigned INT8 |
| Weights | Signed INT8 |
| Bias | Signed INT32 |
| Products | Signed 16-bit |
| Accumulator | Signed 32-bit |
| Intermediate activations | Signed 16-bit |
| Class scores | Signed 32-bit |
| Predicted class | Unsigned integer |

The final widths must be validated against the selected model and the worst-case arithmetic ranges.

## 6.3 Quantization

A simplified symmetric quantization scheme:

\[
q_w =
\operatorname{clip}
\left(
\operatorname{round}\left(\frac{w}{s_w}\right),
-127,127
\right)
\]

where:

- \(w\) is the original floating-point weight.
- \(s_w\) is the quantization scale.
- \(q_w\) is the quantized integer weight.

The inference result must apply the corresponding scale and requantization rules.

The implementation must explicitly define:

- Rounding.
- Saturation.
- Signed representation.
- Accumulator behavior.
- Bias scaling.
- Activation scaling.
- Intermediate feature-map scaling.

Do not assume that INT8 operands automatically imply an INT8 accumulator.

## 6.4 Numerical verification levels

We will use three separate levels of comparison.

**Level 1 — Floating-point reference**

PyTorch inference.

**Level 2 — Quantized software reference**

Integer/fixed-point inference.

**Level 3 — FPGA inference**

RTL computation.

The first numerical acceptance target is:

\[
\text{FPGA output} =
\text{Fixed-point software output}
\]

for all tested intermediate values and final class scores, subject to the explicitly defined arithmetic contract.

Floating-point and quantized models may differ slightly. That difference must be measured rather than hidden.

---

# 7. FPGA CNN Compute Architecture

## 7.1 Layer scheduler

PH5 introduces a layer scheduler responsible for executing the network.

It must:

1. Read the active layer configuration.
2. Configure the convolution engine.
3. Load or select the corresponding weights.
4. Read the input feature map.
5. Execute convolution.
6. Apply bias.
7. Execute activation.
8. Execute pooling when configured.
9. Write the resulting feature map.
10. Advance to the next layer.
11. Trigger the classifier after the final feature extraction stage.

The scheduler must not contain hardcoded assumptions about one particular layer.

## 7.2 Convolution engine

The PH4 convolution engine becomes the foundation.

The following capabilities must be preserved or extended:

- Configurable input channels.
- Configurable output channels.
- Configurable kernel dimensions.
- Configurable stride.
- Configurable padding.
- Signed weights.
- Bias addition.
- Multi-channel accumulation.
- Feature-map addressing.

The convolution operation is:

\[
O(y,x,o)=
b_o+
\sum_{c=0}^{C_{in}-1}
\sum_{i=0}^{K_h-1}
\sum_{j=0}^{K_w-1}
X(yS_h+i-P_h,xS_w+j-P_w,c)
W(i,j,c,o)
\]

The actual implementation must handle boundary conditions according to the configured padding mode.

## 7.3 MAC architecture

The existing PH4 MAC is a reusable foundation.

PH5 should initially prioritize correctness and resource efficiency rather than immediately building a large parallel MAC array.

Recommended implementation strategy:

**Stage 1: Single-MAC sequential architecture**

One MAC datapath performs the required multiply-accumulate operations over multiple cycles.

Advantages:

- Lower hardware resource requirements.
- Easier numerical verification.
- Suitable for the initial small CNN.

**Stage 2: Controlled parallelism**

Investigate multiple MAC lanes.

Advantages:

- Higher throughput.
- Potentially lower inference latency.

Disadvantages:

- More DSP usage.
- More complex memory bandwidth requirements.
- More difficult scheduling.
- Higher resource consumption.

The final decision must be based on measured synthesis and implementation results.

## 7.4 Feature-map memory

A multilayer CNN needs intermediate storage.

The architecture must support at least two logical feature-map buffers.

```text
              FEATURE MAP A
                    |
              CNN Layer N
                    |
                    v
              FEATURE MAP B
                    |
             Activation / Pooling
                    |
                    v
              CNN Layer N+1
                    |
                    v
              FEATURE MAP A
```

This ping-pong arrangement avoids overwriting data that is still being consumed.

The initial implementation can use sequential buffer reuse.

Double buffering is an optional performance extension, not an initial mandatory feature.

Memory capacity must be calculated from the configured dimensions and channel counts.

The implementation must also account for actual BRAM width/depth constraints and memory-port requirements.

## 7.5 Weight and bias storage

Weights must be independent of the convolution engine.

The existing PH4 external coefficient ROM interface should evolve into a more general model-weight interface.

Required capabilities:

- Weight addressing.
- Bias addressing.
- Layer selection.
- Output-channel selection.
- Kernel-coordinate selection.
- Model parameter loading.
- Valid parameter-range checks.

Initially, weights may be initialized through generated memory files.

Later, model loading through UART can be enabled.

This keeps the compute engine independent of a particular model.

## 7.6 ReLU hardware

ReLU is:

\[
ReLU(x)=\max(0,x)
\]

This is comparatively inexpensive in hardware.

It can be implemented using a sign-bit check and a zero-selection path.

The architecture must support configurable activation behavior.

Initial PH5 scope:

- ReLU.
- Activation disabled.

Other activations can remain future extensions unless required by the selected model.

## 7.7 Pooling hardware

Initial pooling target:

Max pooling with:

- Kernel: 2×2.
- Stride: 2.

\[
P(y,x)=
\max
\begin{pmatrix}
X(2y,2x)\\
X(2y,2x+1)\\
X(2y+1,2x)\\
X(2y+1,2x+1)
\end{pmatrix}
\]

Pooling must be configurable independently of the convolution engine.

Average pooling may be investigated later if the selected architecture requires it.

## 7.8 Fully connected classifier

The final classification stage converts the extracted features into class scores.

\[
z_k =
b_k+\sum_{i=0}^{N-1}x_iw_{i,k}
\]

The classifier must produce one score per class.

The final prediction is:

\[
\hat{y}=\operatorname{argmax}_k(z_k)
\]

The FPGA does not need to calculate softmax to determine the predicted class because softmax preserves the ordering of logits.

This saves unnecessary hardware.

Softmax can remain a host-side reporting operation.

The output packet should contain:

- Predicted class index.
- Model identifier or version.
- Inference status.
- Optional class scores.
- Optional diagnostic information.

---

# 8. Host-to-FPGA Communication Architecture

PH5 introduces a real inference communication protocol.

The PH4 echo and convolution transport are useful foundations, but they are not a complete CNN packet protocol.

## 8.1 Packet protocol

A new packet format should support:

- Packet synchronization.
- Packet type.
- Payload length.
- Sequence number.
- Payload.
- Error detection.

Proposed conceptual structure:

```text
+------------+------------+------------+
| Sync       | Packet Type| Sequence   |
+------------+------------+------------+
| Payload Length          | Flags      |
+--------------------------------------+
| Payload ...                           |
+--------------------------------------+
| CRC / Checksum                        |
+--------------------------------------+
```

Exact field widths and CRC selection must be finalized during the protocol work package.

## 8.2 Required packet types

| Packet type | Purpose |
|---|---|
| `PING` | Connection check |
| `CONFIG` | Configure inference parameters |
| `MODEL_INFO` | Identify model |
| `MODEL_DATA` | Transfer model parameters |
| `IMAGE_DATA` | Transfer image data |
| `INFER_START` | Start inference |
| `INFER_STATUS` | Report execution status |
| `CLASS_RESULT` | Return prediction |
| `ERROR` | Report failures |

The initial implementation should support a stop-and-wait transfer mechanism.

Do not assume that the existing 16-entry FIFO can safely receive an entire image or model without controlled buffering.

## 8.3 Input transfer

The target architecture transfers image data directly into the FPGA input-memory subsystem.

```text
Python Image
     |
Preprocessing
     |
Quantization
     |
Packetization
     |
UART
     |
FPGA Packet Controller
     |
Input Memory
     |
CNN Scheduler
```

The existing UART modules should be reused.

The new packet controller should provide explicit error handling and flow control.

## 8.4 Result transfer

The initial PH5 classification interface should return the class index and status.

Optionally, it can also return the complete class-score vector.

Full intermediate feature-map transfer should be supported as a diagnostic capability where practical.

It should not be mandatory for every normal inference operation.

---

# 9. PH5 Project Directory Structure

The new project must be created independently:

`projects/5_dxl_tinycnn/`

PH4 must remain intact.

Proposed directory structure:

```text
projects/
|
+-- 4_dxl_tinycnn/
|   +-- Existing PH4 implementation
|
+-- 5_dxl_tinycnn/
    |
    +-- config/
    |   +-- dxl_tinycnn.json
    |   +-- config_schema.json
    |   +-- model_config.json
    |
    +-- constraints/
    |   +-- Cmod-S7-25-Master.xdc
    |
    +-- docs/
    |   +-- architecture.md
    |   +-- model_specification.md
    |   +-- numerical_contract.md
    |   +-- packet_protocol.md
    |
    +-- ml/
    |   +-- datasets/
    |   +-- notebooks/
    |   +-- src/
    |   |   +-- dataset.py
    |   |   +-- model.py
    |   |   +-- train.py
    |   |   +-- evaluate.py
    |   |   +-- export.py
    |   |   +-- quantize.py
    |   |   +-- fixed_point_reference.py
    |   |
    |   +-- checkpoints/
    |   +-- exported/
    |
    +-- host/
    |   +-- config/
    |   +-- scripts/
    |   +-- notebooks/
    |   +-- images/
    |   +-- protocol/
    |   +-- inference/
    |
    +-- model/
    |   +-- weights/
    |   +-- biases/
    |   +-- metadata/
    |   +-- generated/
    |
    +-- rtl/
    |   +-- common/
    |   |   +-- generated/
    |   |
    |   +-- communication/
    |   |   +-- uart_rx.v
    |   |   +-- uart_tx.v
    |   |   +-- packet_rx.v
    |   |   +-- packet_tx.v
    |   |
    |   +-- memory/
    |   |   +-- input_buffer.v
    |   |   +-- feature_buffer.v
    |   |   +-- weight_memory.v
    |   |   +-- bias_memory.v
    |   |
    |   +-- convolution/
    |   |   +-- line_buffer.v
    |   |   +-- window_generator.v
    |   |   +-- convolution_engine.v
    |   |
    |   +-- compute/
    |   |   +-- mac.v
    |   |   +-- bias_adder.v
    |   |   +-- relu.v
    |   |   +-- max_pool.v
    |   |   +-- fully_connected.v
    |   |   +-- argmax.v
    |   |
    |   +-- control/
    |   |   +-- layer_scheduler.v
    |   |   +-- inference_controller.v
    |   |
    |   +-- top/
    |       +-- dxl_tinycnn_top.v
    |
    +-- simulation/
    |   +-- testbench/
    |   +-- scripts/
    |   +-- vectors/
    |   +-- waveform/
    |
    +-- reference/
    |   +-- inputs/
    |   +-- outputs/
    |   +-- golden_vectors/
    |   +-- intermediate_features/
    |
    +-- reports/
    |   +-- ml/
    |   +-- quantization/
    |   +-- simulation/
    |   +-- synthesis/
    |   +-- implementation/
    |   +-- inference/
    |
    +-- vivado/
        +-- 5_dxl_tinycnn/
```

The actual RTL module decomposition may be adjusted during implementation, but the separation between ML, host software, hardware, model parameters, and verification must be preserved.

---

# 10. Detailed PH5 Work Packages

PH5 will be divided into work packages with measurable acceptance criteria.

## WP00 — PH4 Inheritance and Baseline Audit

**Objective:** Establish a reliable starting point.

Tasks:

1. Review PH4 source files.
2. Identify reusable RTL modules.
3. Verify the PH4 configuration.
4. Preserve existing notebooks.
5. Preserve the PH4 golden vectors.
6. Identify limitations in the existing UART transport.
7. Record the Vivado baseline.
8. Create the new PH5 directory.

Deliverables:

- PH4 inheritance report.
- Reuse matrix.
- PH5 initial directory.
- Baseline configuration.

Acceptance criteria:

- PH4 remains buildable.
- PH5 is independent.
- Existing PH4 tests remain available.
- No existing PH4 evidence is lost.

## WP01 — Master Configuration System

**Objective:** Make the complete project configuration-driven.

Tasks:

1. Define the master JSON schema.
2. Build a configuration validator.
3. Implement derived dimension calculations.
4. Generate the RTL configuration header.
5. Generate Python configuration objects.
6. Generate testbench parameters.
7. Validate layer connectivity.
8. Validate memory capacity.
9. Validate supported numerical widths.
10. Generate a configuration summary report.

Acceptance criteria:

- One authoritative configuration.
- No duplicated manually maintained dimensions.
- Changing image dimensions updates derived dimensions.
- Invalid configurations fail before Vivado synthesis.
- Configuration consistency tests pass.

## WP02 — Software CNN Baseline

**Objective:** Develop the first software classification model.

Tasks:

1. Establish the four-class dataset.
2. Audit dataset licensing and class distribution.
3. Build the preprocessing pipeline.
4. Implement a small custom CNN.
5. Train the model.
6. Record training and validation curves.
7. Evaluate test accuracy.
8. Save the model checkpoint.
9. Export model metadata.
10. Benchmark software inference.

In parallel:

- Investigate pretrained models.
- Evaluate their computational complexity.
- Compare transfer learning with custom training.

Acceptance criteria:

- Reproducible training.
- Defined train/validation/test split.
- Saved model checkpoint.
- Measured classification accuracy.
- Inference produces the expected class-score vector.
- Architecture can be exported into a documented model specification.

The target is not an arbitrary accuracy number before dataset evaluation. We should establish a measured baseline first, then set a defensible improvement target.

## WP03 — Model Export and Quantization

**Objective:** Convert the software model into an FPGA-compatible representation.

Tasks:

1. Extract weights and biases.
2. Define tensor ordering.
3. Define layer metadata.
4. Implement weight quantization.
5. Implement activation quantization.
6. Implement bias conversion.
7. Implement fixed-point software inference.
8. Compare floating-point and quantized inference.
9. Generate hardware-readable parameter files.
10. Record quantization error.

Acceptance criteria:

- Every parameter has a documented address and representation.
- All weights and biases are exported.
- Fixed-point software inference works independently.
- Quantized inference produces a valid classification result.
- The exported model matches the declared configuration.

## WP04 — Model Memory and Parameter Management

**Objective:** Support multiple CNN layers and their parameters.

Tasks:

1. Design weight addressing.
2. Design bias addressing.
3. Implement layer selection.
4. Implement parameter memory.
5. Support generated initialization files.
6. Validate parameter addresses.
7. Verify memory capacity.
8. Integrate the existing coefficient interface where practical.

Acceptance criteria:

- Multiple layer parameter sets can be addressed.
- No layer accesses another layer's parameters unintentionally.
- Address boundaries are verified.
- Model memory usage is reported.

## WP05 — Multichannel Convolution Engine

**Objective:** Extend the PH4 convolution engine for CNN feature maps.

Tasks:

1. Extend input-channel support.
2. Extend output-channel support.
3. Support configurable kernels.
4. Support stride and padding.
5. Support bias addition.
6. Support multiple output channels.
7. Preserve signed arithmetic.
8. Integrate weight addressing.
9. Verify feature-map dimensions.
10. Measure resource utilization.

Acceptance criteria:

- Multichannel convolution passes numerical comparison.
- Multiple output channels are verified.
- Kernel dimensions are configuration-driven.
- No unintended arithmetic overflow occurs.
- Existing PH4 single-layer behavior remains a regression test.

## WP06 — Feature Memory and Layer Scheduling

**Objective:** Execute multiple CNN layers sequentially.

Tasks:

1. Design intermediate feature-map memory.
2. Implement feature-map addressing.
3. Implement input/output buffer selection.
4. Develop layer scheduler.
5. Implement layer completion signals.
6. Implement feature-map handoff.
7. Handle memory read latency.
8. Validate sequential layer execution.

Acceptance criteria:

- At least two consecutive convolution layers execute correctly.
- Intermediate outputs are stored and retrieved correctly.
- Layer scheduling is deterministic.
- Buffer addresses do not overlap incorrectly.
- The scheduler supports configuration-derived dimensions.

## WP07 — Activation and Pooling

**Objective:** Introduce essential CNN operations.

Tasks:

1. Implement ReLU.
2. Verify signed-value behavior.
3. Implement configurable activation enable.
4. Implement 2×2 max pooling.
5. Support configurable pooling stride.
6. Verify output dimensions.
7. Integrate activation and pooling into the layer pipeline.

Acceptance criteria:

- ReLU handles positive, negative, and zero inputs.
- Max pooling returns correct results.
- Pooling dimensions are correct.
- Software and RTL intermediate feature maps agree.

## WP08 — Fully Connected Classifier

**Objective:** Transform the final feature vector into class scores.

Tasks:

1. Flatten the final feature map.
2. Implement fully connected MAC execution.
3. Implement bias addition.
4. Store class scores.
5. Implement argmax.
6. Map predicted index to the configured class list.
7. Verify tie-handling behavior.

Acceptance criteria:

- The classifier supports the configured number of classes.
- All class scores are verified against the fixed-point reference.
- Predicted class index is correct.
- The class mapping is configuration-driven.

## WP09 — Packet Protocol and Input Integration

**Objective:** Establish structured host-to-FPGA inference communication.

Tasks:

1. Specify packet structure.
2. Implement packet reception.
3. Implement payload-length checking.
4. Implement sequence checking.
5. Implement CRC or checksum validation.
6. Implement image transfer.
7. Implement image memory loading.
8. Implement inference-start command.
9. Implement error responses.
10. Implement classification-result transmission.

Acceptance criteria:

- Valid packets are accepted.
- Invalid packets are rejected.
- Partial transfers are handled safely.
- Payload corruption is detected.
- Image data reaches the correct input-memory addresses.
- Classification results can be reconstructed by Python.

## WP10 — Complete CNN Integration

**Objective:** Connect the complete model into one inference system.

Target pipeline:

```text
IMAGE
  |
INPUT MEMORY
  |
CONVOLUTION 1
  |
BIAS + RELU
  |
POOLING
  |
CONVOLUTION 2
  |
BIAS + RELU
  |
POOLING
  |
FEATURE EXTRACTION
  |
FULLY CONNECTED
  |
ARGMAX
  |
CLASSIFICATION RESULT
```

Tasks:

1. Integrate all required RTL modules.
2. Load model parameters.
3. Execute the configured layer sequence.
4. Store intermediate features.
5. Generate final class scores.
6. Return the predicted class.
7. Verify complete inference.

Acceptance criteria:

- At least one complete multilayer model executes in RTL simulation.
- FPGA results agree with the fixed-point software reference.
- All intermediate layers can be independently checked.
- Classification output is correct for the regression dataset.

## WP11 — Verification, Synthesis and Optimization

**Objective:** Establish implementation quality.

Tasks:

1. Create unit testbenches.
2. Create integration testbench.
3. Compare against fixed-point reference.
4. Test multiple images.
5. Test multiple configurations.
6. Run Vivado synthesis.
7. Run implementation.
8. Generate bitstream.
9. Record utilization.
10. Record timing.
11. Record memory utilization.
12. Investigate bottlenecks.
13. Optimize MAC scheduling and memory access.

Metrics:

- LUT usage.
- Flip-flop usage.
- DSP usage.
- BRAM usage.
- Maximum operating frequency.
- Inference clock cycles.
- Inference latency.
- Throughput.
- Model parameter count.
- Numerical error.
- Classification agreement.

Acceptance criteria:

- No unexplained simulation mismatches.
- No unresolved implementation errors.
- Timing requirements are met under the declared constraints.
- Resource usage is documented.
- A reproducible bitstream is generated.

## WP12 — PH5 Closure

**Objective:** Consolidate the completed accelerator.

Deliverables:

- Final architecture document.
- Configuration specification.
- Model specification.
- Software training report.
- Quantization report.
- RTL verification report.
- Synthesis and implementation report.
- Inference comparison report.
- PH5 merge report.

The final closure must explicitly identify implemented features, deferred features, and remaining limitations.

---

# 11. Verification Strategy

PH5 will use a layered verification strategy.

## 11.1 Unit-level verification

Each hardware block is tested independently.

| Module | Required tests |
|---|---|
| MAC | Signed multiplication, accumulation, overflow |
| Weight memory | Addressing and read latency |
| Feature memory | Read/write and boundaries |
| Convolution | Multiple kernels and channels |
| ReLU | Negative, zero, positive |
| Pooling | Max selection and boundaries |
| Fully connected | Weight accumulation |
| Argmax | Correct class selection |
| Scheduler | Layer sequencing |
| Packet receiver | Valid and invalid packets |

## 11.2 Integration verification

The complete RTL model must be compared against the fixed-point Python reference.

Comparison stages:

1. Input image.
2. First convolution.
3. First activation.
4. First pooling.
5. Subsequent convolution.
6. Final feature vector.
7. Class scores.
8. Predicted class.

This makes debugging much easier than comparing only the final classification.

## 11.3 Golden-vector strategy

PH4 golden vectors must remain intact.

PH5 will add:

- Model-specific input vectors.
- Quantized weight vectors.
- Intermediate feature-map vectors.
- Fully connected output vectors.
- Final class predictions.

Every vector must identify:

- Configuration version.
- Model version.
- Input image.
- Quantization format.
- Expected output.
- Numerical comparison policy.

## 11.4 Classification verification

Two separate measurements are required.

**Numerical agreement**

\[
\text{FPGA logits} \quad \text{vs.} \quad
\text{Fixed-point software logits}
\]

**Classification agreement**

\[
\hat y_{FPGA}=\hat y_{software}
\]

The first measures arithmetic correctness.

The second measures inference consistency.

Classification accuracy against the dataset's ground-truth labels is a third, separate metric.

These three measurements must not be confused.

---

# 12. Resource and Performance Strategy

The Cmod S7-25 is a resource-constrained FPGA.

PH5 must prioritize architecture efficiency.

## 12.1 Hardware resources

The XC7S25 device provides approximately:

| Resource | Available |
|---|---:|
| Slice LUTs | 14,600 |
| Slice registers | 29,200 |
| DSP slices | 80 |
| Block RAM | 45 BRAM tiles |

These are device capacities, not PH5 resource budgets.

Actual available resources must be checked against the implementation reports and the existing PH4 baseline.

## 12.2 Initial architectural strategy

Recommended:

- INT8 weights.
- INT8 input pixels.
- Controlled fixed-point activation widths.
- 32-bit accumulation initially.
- Sequential MAC execution.
- Reusable convolution datapath.
- Reusable weight memory.
- Feature-map buffer reuse.
- Small CNN architecture.

Avoid starting with:

- Large pretrained networks.
- Excessively wide feature maps.
- Large parallel MAC arrays.
- Full floating-point hardware.
- Unnecessary softmax hardware.
- Excessive intermediate memory duplication.

## 12.3 Performance measurements

For every complete model, record:

\[
T_{inference}=
\frac{N_{cycles}}{f_{clock}}
\]

Also record:

- Input transfer time.
- Model loading time.
- FPGA computation time.
- Output transfer time.
- Total host-to-result latency.

This separation is important.

UART latency must not be mistaken for CNN compute latency.

The accelerator should be evaluated using both compute-only performance and end-to-end performance.

---

# 13. PH5 and PH6 Scope Boundary

The following division is established for the project roadmap.

## 13.1 PH5 — Functional Multilayer CNN Accelerator

PH5 includes:

| Feature | PH5 target |
|---|---|
| UART packet protocol | Implement |
| Image transfer directly into compute memory | Implement |
| UART feature-map transmission | Implement where needed for diagnostics |
| Real-time classification | Implement functional inference pipeline |
| Multi-layer CNN | Implement |
| ReLU hardware | Implement |
| Pooling hardware | Implement |
| Multiple convolution kernels | Implement |
| Model weight and bias management | Implement |
| Fully connected classifier | Implement |
| Argmax | Implement |
| Software CNN training | Develop in parallel |
| Pretrained model evaluation | Develop in parallel |
| Fixed-point model export | Implement |
| Software/FPGA numerical comparison | Implement |
| Synthesis and resource analysis | Complete |

Here, real-time classification means that the FPGA can execute inference as an autonomous hardware computation after receiving the required input and model parameters.

It does not yet mean continuous camera-stream processing.

## 13.2 PH6 — Physical Classification Demonstration

PH6 is reserved for the final physical demonstration and reproducible host workflow.

| Feature | PH6 target |
|---|---|
| Physical board demonstration of convolution | Verify |
| Physical multilayer inference demonstration | Verify |
| Jupyter image-transfer workflow | Finalize |
| Model loading workflow | Finalize |
| Physical classification result reception | Demonstrate |
| End-to-end prediction comparison | Demonstrate |
| Final performance measurement | Complete |
| Demonstration documentation | Complete |

The distinction is deliberate:

**PH5 establishes the functional accelerator. PH6 establishes the final reproducible physical demonstration.**

PH5 may use physical testing for debugging and intermediate validation. PH6 is not a prohibition on using the board during PH5.

---

# 14. PH5 Milestone Schedule

The schedule is organized by engineering dependencies rather than fixed calendar promises.

| Milestone | Work packages | Expected outcome |
|---|---|---|
| M0 | WP00 | PH4 inheritance closed |
| M1 | WP01 | Configuration system operational |
| M2 | WP02 | Software CNN baseline trained |
| M3 | WP03 | Quantized model exported |
| M4 | WP04 | Model memory operational |
| M5 | WP05 | Multichannel convolution verified |
| M6 | WP06 | Layer scheduling and intermediate memory |
| M7 | WP07 | ReLU and pooling verified |
| M8 | WP08 | Classifier and argmax verified |
| M9 | WP09 | Packet and input integration |
| M10 | WP10 | Complete multilayer inference |
| M11 | WP11 | Synthesis, implementation, and optimization |
| M12 | WP12 | PH5 closure |

The ML track should begin immediately and progress alongside WP01–WP06.

It must not wait for the complete FPGA implementation.

Likewise, hardware development must not wait until the model has been fully optimized.

An early small software model should be used as the first hardware integration target.

---

# 15. Learning Objectives

PH5 is also a transition from basic digital hardware development into computer architecture and hardware acceleration.

The following subjects should be learned alongside implementation.

| Subject | Expected learning outcome |
|---|---|
| CNN architecture | Understand feature extraction and classification |
| Transfer learning | Understand pretrained weights and model adaptation |
| Training | Understand loss, backpropagation, and optimization |
| Quantization | Convert floating-point models into fixed-point arithmetic |
| Fixed-point arithmetic | Understand scaling, rounding, and saturation |
| Multichannel convolution | Understand CNN computation |
| Memory architecture | Understand feature-map and weight storage |
| Hardware scheduling | Understand layer orchestration |
| RTL verification | Validate hardware against mathematical references |
| FPGA optimization | Evaluate resource and timing trade-offs |
| Computer architecture | Understand throughput, latency, parallelism, and data movement |

The goal is not merely to make the design work.

The goal is to understand why the architecture works and what trade-offs determine its performance.

---

# 16. PH5 Definition of Done

PH5 can be considered complete when all mandatory conditions below are satisfied.

## Configuration

- [ ] Master configuration is authoritative.
- [ ] Python configuration generation works.
- [ ] RTL configuration generation works.
- [ ] Derived dimensions are verified.
- [ ] Invalid configurations are rejected.
- [ ] Multiple input resolutions are supported within declared hardware limits.

## Machine learning

- [ ] Four-class software baseline exists.
- [ ] Dataset and licensing are documented.
- [ ] Training is reproducible.
- [ ] Model checkpoint is saved.
- [ ] Software evaluation is documented.
- [ ] Model export works.
- [ ] Quantized software inference works.

## FPGA hardware

- [ ] Multichannel convolution works.
- [ ] Multiple layers execute sequentially.
- [ ] Intermediate feature maps are stored correctly.
- [ ] ReLU works.
- [ ] Pooling works.
- [ ] Fully connected classification works.
- [ ] Argmax returns the correct class.
- [ ] Model parameters are independently addressable.

## Integration

- [ ] Packet protocol works.
- [ ] Image transfer works.
- [ ] Image data reaches compute memory.
- [ ] Inference can be started through the host interface.
- [ ] Classification results are returned.
- [ ] Invalid packets and transfer errors are handled.

## Verification and implementation

- [ ] RTL agrees with fixed-point software.
- [ ] Intermediate feature maps are verified.
- [ ] Final class scores are verified.
- [ ] Predicted class agrees with software.
- [ ] Resource utilization is documented.
- [ ] Timing analysis is complete.
- [ ] Bitstream generation succeeds.
- [ ] PH5 reports are generated.

Physical demonstration and final Jupyter workflow sign-off remain PH6 deliverables.

---

# 17. Final Engineering Direction

PH5 is a significant increase in complexity compared with PH4.

We should not attempt to build a large CNN immediately.

The recommended progression is:

**First:** Make the configuration system reliable.

**Second:** Build a small software CNN and establish a real classification baseline.

**Third:** Convert the trained model into fixed-point parameters.

**Fourth:** Extend the existing PH4 hardware to support multiple channels and layers.

**Fifth:** Add activation, pooling, feature-map memory, and classification.

**Sixth:** Verify that FPGA inference reproduces the fixed-point software result.

**Seventh:** Optimize the design for the Spartan-7 resource constraints.

The final objective is not to create a Python-controlled image-processing demonstration.

It is to create an independently operating CNN inference accelerator.

The Python environment should prepare data, load models, initiate inference, and verify results. The FPGA should execute the actual neural-network computation.

## Final PH5 Mission

**Build a configurable, fixed-point, multilayer CNN inference accelerator on the Cmod S7-25 capable of classifying images into Cat, Dog, Deer, and Horse, with hardware predictions numerically validated against an independent software reference.**

The architecture must remain extensible to different image dimensions, channel counts, kernels, layer configurations, and class counts, subject to validated FPGA resource constraints.

**PH4:** Single-layer convolution accelerator.

**PH5:** Configurable multilayer CNN classification accelerator.

**PH6:** Reproducible physical FPGA classification demonstration.

---

**Document status:** Initial PH5 architecture baseline.

**Architecture principle:** Configuration-driven, modular, numerically verifiable, and resource-aware.

**Next engineering milestone:** WP00 — PH4 Inheritance Audit, followed by WP01 — Master Configuration System.
