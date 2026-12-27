
# DebXel D3
## PH5 Architecture and Engineering Plan

**Project:** DXL TinyCNN  
**Workspace:** DebXel  
**Branch:** `dec/bw1/d3/ph5`  
**Project directory:** `projects/5_dxl_tinycnn/`  
**Documentation:** `docs/ph5/architecture.md`  
**Target hardware:** Digilent Cmod S7-25  
**FPGA:** Xilinx Spartan-7 XC7S25 (`xc7s25csga225-1`)  
**Toolchain:** AMD Vivado 2025.2  
**Architecture milestone:** Configurable Multilayer CNN Inference Accelerator  
**Status:** Software architecture established / FPGA multilayer implementation in progress

---

# 1. Executive Summary

## 1.1 PH5 mission

PH4 established a functioning single-layer convolution accelerator on the Cmod S7-25 FPGA.

PH5 extends this foundation into a configurable multilayer CNN inference accelerator.

The primary objective is to implement a complete image classification pipeline:

**RGB Image → CNN Feature Extraction → Classification → Predicted Class**

The initial classification target contains four categories:

1. Cat
2. Dog
3. Deer
4. Horse

The architecture must remain configurable rather than permanently restricting the design to one specific model.

The following properties must be configurable:

- Input image dimensions.
- Input channel count.
- Input numerical representation.
- Number of CNN layers.
- Layer types.
- Input and output channel counts.
- Kernel dimensions.
- Stride and padding.
- Activation functions.
- Pooling configuration.
- Number of output classes.
- Weight and bias precision.
- Activation and accumulator precision.
- Model parameters and their storage layout.

The initial software model uses five layers:

- Four convolutional layers.
- One fully connected classifier.

## 1.2 Current software baseline

The current model uses RGB images with a 32 × 32 spatial resolution.

The architecture is:

| Layer | Operation | Input | Output |
|---|---|---|---|
| 0 | Conv2D + ReLU + MaxPool | 32×32×3 | 16×16×16 |
| 1 | Conv2D + ReLU + MaxPool | 16×16×16 | 8×8×32 |
| 2 | Conv2D + ReLU + MaxPool | 8×8×32 | 4×4×32 |
| 3 | Conv2D + ReLU + MaxPool | 4×4×32 | 2×2×64 |
| 4 | Fully Connected | 256 | 4 |

Current exported model metrics:

| Metric | Result |
|---|---:|
| FP32 test accuracy | 80.35% |
| INT8 test accuracy | 80.325% |
| Total weights | 33,712 |
| Total biases | 148 |
| Total parameters | 33,860 |
| Total MACs | 2,507,776 |

These measurements describe the software model.

They do not establish FPGA inference accuracy or hardware performance.

The next engineering objective is to reproduce the quantized software inference results in RTL.

## 1.3 Main engineering objectives

PH5 has six primary objectives:

1. Maintain a reproducible software training and inference reference.
2. Establish a centralized, configurable CNN architecture.
3. Implement reusable multilayer convolution hardware.
4. Implement intermediate feature-map storage and layer scheduling.
5. Implement fixed-point classification and numerical verification.
6. Establish a reproducible host-to-FPGA inference interface.

The central research question is:

**Can a resource-constrained Spartan-7 FPGA execute a configurable multilayer CNN and reproduce the results of an independently verified fixed-point software reference?**

## 1.4 Development philosophy

PH5 maintains three connected development tracks.

| Track | Responsibility | Main result |
|---|---|---|
| Track A | FPGA hardware | CNN inference accelerator |
| Track B | Software ML | Training, evaluation, quantization and export |
| Track C | Hardware/software integration | Model loading, image transfer and verification |

Python prepares the input image, trains and exports the model, supplies model parameters, and verifies hardware results.

The FPGA must execute the actual CNN inference calculations independently.

---

# 2. PH4 Inheritance and Current Baseline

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

PH4 established:

- UART communication.
- Image-frame reception.
- Parameterized convolution windows.
- Signed coefficient multiplication.
- Multi-beat accumulation.
- Output buffering.
- External coefficient ROM access.
- Python reference comparison.
- Integrated RTL simulation.
- FPGA implementation and physical testing.

PH5 must preserve the verified PH4 functionality.

## 2.2 PH4 components to preserve

| Component | PH5 treatment |
|---|---|
| UART RX | Reuse |
| UART TX | Reuse |
| Streaming line buffer | Generalize |
| MAC datapath | Reuse and extend |
| Convolution controller | Reference for new scheduler |
| Coefficient ROM interface | Extend for model parameters |
| Output FIFO | Reuse |
| Configuration infrastructure | Extend |
| Python convolution reference | Preserve |
| Existing golden vectors | Preserve |

## 2.3 Important distinction

PH4 is a single-layer convolution accelerator.

PH5 is a multilayer CNN inference accelerator.

The new architecture requires:

- Multichannel convolution.
- Multiple output channels.
- Layer scheduling.
- Feature-map memory.
- Weight and bias management.
- Activation functions.
- Pooling.
- Fully connected computation.
- Classification and argmax.

The primary architectural change is the transition from a fixed convolution pipeline to a reusable compute engine controlled by configurable layer metadata.

---

# 3. System-Level Architecture

## 3.1 Proposed architecture

```text
                   HOST COMPUTER
                         |
                  Python / Jupyter
                         |
          +--------------+--------------+
          |                             |
      Input Image                   CNN Model
          |                             |
     RGB Preprocessing              Model Export
          |                             |
     Image Quantization             Weight Quantization
          |                             |
     Input Serialization            Model Manifest
          |                             |
          +--------------+--------------+
                         |
                    UART Interface
                         |
                    FPGA SYSTEM
                         |
                   Packet Controller
                         |
                Input / Model Manager
                         |
                  Layer Scheduler
                         |
          +--------------+--------------+
          |                             |
     Feature Memory                Parameter Memory
          |                       Weights / Biases
          +--------------+--------------+
                         |
                  CNN COMPUTE ENGINE
                         |
                 Reusable MAC Engine
                         |
                 Convolution Engine
                         |
                    Bias Addition
                         |
                    Activation
                         |
                      Pooling
                         |
                Intermediate Feature Map
                         |
                   Next CNN Layer
                         |
                  Fully Connected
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
                 Software Comparison
                         |
                  Accuracy / Latency
```

This is the target logical architecture.

Implementation will be incremental.

## 3.2 Architectural separation

| Subsystem | Responsibility |
|---|---|
| Communication | Receive and transmit packets |
| Configuration | Provide global and layer configurations |
| Input manager | Receive and validate image data |
| Weight manager | Provide model weights |
| Bias manager | Provide layer biases |
| Layer scheduler | Execute configured layers |
| Feature memory | Store intermediate activations |
| MAC engine | Perform multiply-accumulate operations |
| Convolution engine | Execute convolution |
| Activation engine | Apply activation functions |
| Pooling engine | Reduce spatial dimensions |
| Classifier | Calculate class scores |
| Argmax | Select predicted class |
| Output manager | Package inference results |

The compute engine must be independent of individual layer names.

For example, `conv1`, `conv2`, `conv3`, and `conv4` should use the same reusable convolution hardware with different configuration records.

---

# 4. Master Configuration Architecture

## 4.1 Single source of truth

The authoritative configuration is:

`projects/5_dxl_tinycnn/config/dxl_tinycnn.json`

This file defines the complete project configuration.

Configuration-dependent artifacts must be generated or validated against this source.

```text
                 dxl_tinycnn.json
                  MASTER CONFIG
                        |
              Configuration Validator
                        |
               Configuration Compiler
                        |
          +-------------+-------------+
          |             |             |
       Python       Verilog VH     SystemVerilog
       Config       Global Config   Layer Package
          |             |             |
      ML Pipeline    RTL Modules   Layer Scheduler
          |             |             |
      Model Export   Hardware      Testbench
          |             |             |
          +-------------+-------------+
                        |
                  Verification
```

The JSON remains the source of truth.

Generated files must never be manually edited.

## 4.2 Configuration structure

The master configuration is divided into logical sections:

| Section | Responsibility |
|---|---|
| hardware | FPGA device, clock and UART |
| image | Input dimensions, channels and preprocessing |
| arithmetic | Rounding, overflow and activation behavior |
| memory | Feature-map and parameter storage |
| compute | MAC architecture and compute capabilities |
| control | Scheduler and handshake architecture |
| transport | UART transport configuration |
| communication | Packet protocol |
| model | Class names and model metadata |
| quantization | Numerical representation |
| cnn | Layer topology and individual layer configurations |
| execution | Software and inference workflow |
| verification | Numerical and structural tests |

## 4.3 Global configuration versus layer configuration

PH5 uses two different levels of generated RTL configuration.

### Global configuration

Generated file:

`rtl/common/generated/dxl_tinycnn_config.vh`

This contains project-wide parameters, including:

- `CNN_NUM_LAYERS`
- `CNN_NUM_CLASSES`
- `CNN_TOTAL_PARAMS`
- `CNN_TOTAL_WEIGHTS`
- `CNN_TOTAL_BIASES`
- `CNN_TOTAL_MACS`
- `CNN_FRAC_BITS`
- `CNN_ACC_BITS`
- `CNN_ACC_SIGNED`
- `IMG_H_IN`
- `IMG_W_IN`
- `IMG_CHANNELS_IN`
- `CONV_KERNEL_H`
- `CONV_KERNEL_W`

These parameters describe global hardware and model properties.

### Layer configuration

Generated file:

`rtl/common/generated/dxl_tinycnn_config_pkg.sv`

This contains the layer configuration array.

Each layer has a common configuration structure containing the properties needed by the scheduler.

The package describes:

- Layer type.
- Input dimensions.
- Output dimensions.
- Input channels.
- Output channels.
- Kernel dimensions.
- Stride.
- Padding.
- Pooling.
- Activation.
- Weight count.
- Bias count.
- Parameter count.
- MAC count.

The number of entries is derived from the JSON layer list.

Adding a layer must not require manually creating another set of layer-specific macros.

## 4.4 Verilog and SystemVerilog compatibility

The global `.vh` header is a Verilog preprocessor header.

Both Verilog and SystemVerilog modules can consume it using:

```verilog
`include "dxl_tinycnn_config.vh"
```

The layer package is SystemVerilog.

A SystemVerilog module can import it using:

```systemverilog
import dxl_tinycnn_config_pkg::*;
```

A pure Verilog `.v` module cannot directly import a SystemVerilog package.

Therefore:

- Pure Verilog modules should consume global macros from `.vh`.
- SystemVerilog modules should consume the layer package.
- A SystemVerilog wrapper or scheduler should provide layer configuration to legacy Verilog compute modules through explicit ports.

The two generated files must always originate from the same JSON configuration and share the same configuration hash.

## 4.5 Derived parameters

The configuration compiler must automatically calculate:

- Convolution output dimensions.
- Pooling output dimensions.
- Layer input and output dimensions.
- Weight count.
- Bias count.
- Parameter count.
- MAC count.
- Total model parameters.
- Total model MACs.
- Largest feature-map size.
- Buffer capacity.
- Memory address widths.

For convolution:

$$
H_{out} =
\left\lfloor
\frac{H_{in}+2P-K_h}{S}
\right\rfloor+1
$$

$$
W_{out} =
\left\lfloor
\frac{W_{in}+2P-K_w}{S}
\right\rfloor+1
$$

For convolution MAC operations:

$$
MACs =
H_{out}W_{out}C_{out}K_hK_wC_{in}
$$

For parameter count:

$$
P =
C_{out}C_{in}K_hK_w+C_{out}
$$

The fully connected layer uses:

$$
P = N_{in}N_{out}+N_{out}
$$

The compiler must reject inconsistent layer connections and invalid dimensions.

## 4.6 Configuration flexibility

The number of layers must be controlled by the `cnn.layers` array.

For example:

```json
{
  "cnn": {
    "layers": [
      {
        "name": "conv1",
        "type": "conv2d"
      },
      {
        "name": "conv2",
        "type": "conv2d"
      },
      {
        "name": "classifier",
        "type": "fully_connected"
      }
    ]
  }
}
```

The actual configuration must include all required parameters for each layer.

The generator must derive the layer count from the array rather than requiring duplicated manually maintained values.

Supported initial layer types:

- `conv2d`
- `fully_connected`

Supported initial activations:

- `none`
- `relu`

Supported initial pooling:

- `none`
- `max`
- `average` (subject to hardware implementation)

The configuration compiler must reject unsupported operations.

**Configurable does not mean every theoretical architecture is automatically supported by the hardware.**

Every configuration must remain compatible with the available compute units, memory capacity and scheduler.

---

# 5. Software Machine Learning Architecture

## 5.1 Development pipeline

```text
Dataset
   |
Dataset Exploration
   |
Dataset Preprocessing
   |
CNN Architecture
   |
Training Experiments
   |
Model Evaluation
   |
Checkpoint Selection
   |
Weight Export
   |
Quantization
   |
Integer Inference
   |
FPGA Model Export
```

The software pipeline uses Python, PyTorch and Jupyter Notebook.

The notebook provides a reproducible experimental environment with visualizations of:

- Dataset samples.
- Class distribution.
- Model architecture.
- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Confusion matrix.
- Quantization error.
- Prediction comparison.

## 5.2 Dataset and classification target

The initial target consists of four categories:

- Cat.
- Dog.
- Deer.
- Horse.

The input representation is RGB.

The current model uses:

- Width: 32 pixels.
- Height: 32 pixels.
- Channels: 3.
- Pixel precision: 8 bits.
- Input layout: HWC.

The dataset must maintain consistent preprocessing and class definitions.

Dataset provenance, licensing, class distribution and train/validation/test separation must be documented.

## 5.3 Current CNN architecture

The current software architecture is a custom CNN with four convolutional layers followed by one fully connected classifier.

```text
Input: 32 x 32 x 3
          |
Conv1: 3 -> 16
ReLU
MaxPool 2x2
          |
16 x 16 x 16
          |
Conv2: 16 -> 32
ReLU
MaxPool 2x2
          |
8 x 8 x 32
          |
Conv3: 32 -> 32
ReLU
MaxPool 2x2
          |
4 x 4 x 32
          |
Conv4: 32 -> 64
ReLU
MaxPool 2x2
          |
2 x 2 x 64
          |
Flatten: 256
          |
Fully Connected: 256 -> 4
          |
Class Scores
```

The architecture is defined by the master JSON configuration.

The model must not rely on individually hardcoded layer definitions in RTL.

## 5.4 Current model statistics

| Layer | Weights | Biases | Parameters | MACs |
|---|---:|---:|---:|---:|
| conv1 | 432 | 16 | 448 | 442,368 |
| conv2 | 4,608 | 32 | 4,640 | 1,179,648 |
| conv3 | 9,216 | 32 | 9,248 | 589,824 |
| conv4 | 18,432 | 64 | 18,496 | 294,912 |
| classifier | 1,024 | 4 | 1,028 | 1,024 |
| **Total** | **33,712** | **148** | **33,860** | **2,507,776** |

The largest feature map contains 4,096 elements.

These values are derived from the current 32 × 32 RGB configuration.

Changing the input resolution or layer topology changes these values.

## 5.5 Current experimental results

The exported model manifest reports:

| Metric | FP32 | Quantized INT8 |
|---|---:|---:|
| Test accuracy | 80.35% | 80.325% |

The observed accuracy difference is:

$$
\Delta Accuracy = 0.025\text{ percentage points}
$$

This indicates that the current quantization approach preserves the software classification performance closely.

However, the final acceptance criteria must also include:

- Exact exported parameter verification.
- Integer inference reproducibility.
- Intermediate feature-map comparison.
- Class-score comparison.
- Final prediction comparison.

The software results are the current baseline, not proof of FPGA equivalence.

---

# 6. Fixed-Point Numerical Architecture

## 6.1 Numerical pipeline

```text
PyTorch Floating-Point Model
           |
      Model Export
           |
    Weight Quantization
           |
    Bias Quantization
           |
   Integer Parameters
           |
    Fixed-Point Python
           |
   Numerical Verification
           |
    FPGA RTL Mapping
```

The hardware and fixed-point reference must implement the same arithmetic contract.

## 6.2 Current numerical configuration

| Data | Representation |
|---|---|
| Input | Unsigned INT8 |
| Weight | Signed INT8 |
| Bias | Signed INT32 |
| Activation | Signed INT16 |
| Accumulator | Signed INT32 |
| Class score | Signed integer |
| Class index | Unsigned integer |
| Fractional bits | 7 |

The numerical configuration is controlled by:

`config/dxl_tinycnn.json`

## 6.3 Weight architecture

The convolution weight layout is:

`OHWI`

This represents:

```text
Output Channel
    |
Height
    |
Width
    |
Input Channel
```

For a convolution layer:

$$
W \in
\mathbb{Z}^{C_{out}\times K_h\times K_w\times C_{in}}
$$

The fully connected layer uses a separate matrix representation.

The classifier weights are stored as:

$$
W_{FC} \in
\mathbb{Z}^{N_{out}\times N_{in}}
$$

The current classifier has:

- 256 input features.
- 4 output features.
- 1,024 weights.
- 4 biases.

The model exporter must preserve the expected tensor ordering.

## 6.4 Bias and accumulator representation

The bias is represented using signed INT32.

The current exported manifest records a bias fractional precision of 14 bits.

The implementation must preserve the exact scale relationship between:

- Input.
- Weight.
- Product.
- Accumulator.
- Bias.
- Intermediate activation.

The hardware must not assume that all values share the same fractional precision.

## 6.5 Rounding and overflow

Current numerical configuration:

- Rounding: round to nearest.
- Overflow: saturation.
- Accumulator: signed 32-bit.

The exported model specifies the rounding operation:

$$
q_{out} =
(acc + 2^{f-1}) >> f
$$

The RTL implementation must reproduce the software reference's exact signed rounding behavior.

The implementation must also verify saturation boundaries.

## 6.6 Numerical verification levels

Three independent inference levels are maintained.

**Level 1: Floating-point reference**

PyTorch model inference.

**Level 2: Quantized software reference**

Integer/fixed-point model inference.

**Level 3: FPGA inference**

RTL hardware computation.

The main hardware acceptance condition is:

$$
Output_{FPGA} = Output_{Integer}
$$

for the tested intermediate values and final class scores under the same arithmetic contract.

Floating-point and integer results may differ.

That difference must be measured separately.

---

# 7. FPGA CNN Compute Architecture

## 7.1 Layer scheduler

The layer scheduler is responsible for executing the configured CNN.

It must:

1. Read the active layer configuration.
2. Select the layer type.
3. Configure the compute engine.
4. Select the corresponding input feature map.
5. Select the appropriate weights and biases.
6. Execute convolution or fully connected computation.
7. Apply the configured activation.
8. Apply pooling when configured.
9. Write the resulting feature map.
10. Advance to the next layer.
11. Trigger classification after feature extraction.

The scheduler must use the generated layer configuration rather than hardcoding `conv1`, `conv2`, `conv3`, or `conv4`.

## 7.2 Reusable convolution engine

The PH4 convolution engine becomes the foundation of PH5.

The engine must support:

- Configurable input channels.
- Configurable output channels.
- Configurable kernel height and width.
- Configurable stride.
- Configurable padding.
- Signed weights.
- Bias addition.
- Multichannel accumulation.
- Configurable feature-map dimensions.

The same convolution engine must execute all four convolution layers.

The layer configuration changes between executions, but the underlying compute architecture remains reusable.

## 7.3 MAC architecture

The initial PH5 architecture prioritizes resource efficiency.

### Stage 1: Sequential reusable MAC

One MAC datapath executes the required multiplication and accumulation operations over multiple cycles.

Advantages:

- Lower resource utilization.
- Reusable compute hardware.
- Simpler numerical verification.
- Reduced multiplier count.
- Suitable for the initial Spartan-7 implementation.

### Stage 2: Controlled parallelism

Multiple MAC lanes may be introduced after the sequential implementation is verified.

Potential benefits:

- Higher throughput.
- Lower inference latency.

Trade-offs:

- Higher DSP utilization.
- Higher memory bandwidth requirements.
- More complex control.
- Increased resource consumption.

The final architecture must be selected using measured synthesis and implementation results.

## 7.4 Multichannel convolution

For each output channel, the convolution engine accumulates contributions from every input channel.

$$
O(y,x,o)=
b_o+
\sum_c
\sum_i
\sum_j
X(yS+i-P,xS+j-P,c)
W(o,i,j,c)
$$

The implementation must preserve the configured tensor ordering.

Channel accumulation must be completed before applying the output activation.

## 7.5 Feature-map memory

PH5 requires intermediate feature-map storage.

The initial architecture uses two logical feature-map buffers.

```text
             FEATURE MAP A
                   |
              CNN LAYER N
                   |
                   v
             FEATURE MAP B
                   |
            Activation / Pooling
                   |
                   v
              CNN LAYER N+1
                   |
                   v
             FEATURE MAP A
```

The buffers must support changing feature-map dimensions between layers.

Double buffering is not initially mandatory.

Memory capacity must be derived from the configured architecture.

The largest feature map in the current model contains 4,096 elements.

The actual memory implementation must be evaluated against the XC7S25 BRAM and distributed RAM resources.

## 7.6 Weight and bias storage

Model parameters must remain independent of the compute engine.

Required capabilities:

- Layer selection.
- Weight addressing.
- Bias addressing.
- Output-channel selection.
- Kernel-coordinate selection.
- Input-channel selection.
- Parameter-range validation.

Initial implementation:

Generated model parameter files and memory initialization.

Future extension:

Model parameter loading through UART.

The model manifest must identify the parameter files and their corresponding layer configurations.

## 7.7 Activation hardware

Initial supported activation:

ReLU.

$$
ReLU(x)=\max(0,x)
$$

ReLU can be implemented through sign detection and zero selection.

Activation behavior is configured independently for each layer.

Unsupported activation types must be rejected by the configuration validator.

## 7.8 Pooling hardware

Initial pooling operation:

MaxPool 2 × 2 with stride 2.

$$
P(y,x)=
\max
\begin{pmatrix}
X(2y,2x)\\
X(2y,2x+1)\\
X(2y+1,2x)\\
X(2y+1,2x+1)
\end{pmatrix}
$$

The current model applies this pooling operation after every convolution layer.

The pooling unit must receive its dimensions from the active layer configuration.

Average pooling remains a possible extension.

## 7.9 Fully connected classifier

The classifier receives the flattened output of the final convolution layer.

Current configuration:

$$
2\times2\times64=256
$$

The classifier computes:

$$
y_o=b_o+\sum_{i=0}^{255}x_iW_{o,i}
$$

for four output classes.

The classifier must support configurable input and output feature counts.

## 7.10 Argmax

The classification engine selects the largest class score.

$$
class_{predicted}=
\operatorname{argmax}(y_0,y_1,y_2,y_3)
$$

The initial implementation returns a class index.

The host software maps that index to:

| Index | Class |
|---|---|
| 0 | Cat |
| 1 | Dog |
| 2 | Deer |
| 3 | Horse |

Returning the complete class-score vector is an optional diagnostic feature.

---

# 8. Memory Architecture

## 8.1 Memory hierarchy

The CNN requires three principal storage categories.

| Memory | Contents |
|---|---|
| Input memory | RGB input image |
| Feature memory | Intermediate activations |
| Parameter memory | Weights and biases |

Output memory stores the final class scores and inference status.

## 8.2 Input memory

The current input image contains:

$$
32\times32\times3=3072
$$

elements.

At 8 bits per pixel:

$$
3072\text{ bytes}
$$

Input data uses HWC ordering.

The image is transmitted in row-major order.

## 8.3 Feature-map memory

The feature-map storage must support all intermediate layers.

Current feature-map sizes:

| Stage | Elements |
|---|---:|
| Input | 3,072 |
| Conv1 output | 4,096 |
| Conv2 output | 2,048 |
| Conv3 output | 512 |
| Conv4 output | 256 |
| Classifier output | 4 |

The largest feature map is the first convolution output.

Feature-map addressing must be generated from the active layer dimensions.

## 8.4 Parameter memory

Current parameter requirements:

| Layer | Parameters |
|---|---:|
| Conv1 | 448 |
| Conv2 | 4,640 |
| Conv3 | 9,248 |
| Conv4 | 18,496 |
| Classifier | 1,028 |
| Total | 33,860 |

Weights and biases must have separate addressing or an explicitly documented combined layout.

## 8.5 Memory architecture decision

The initial implementation uses reusable feature-map buffers and parameter storage.

The final memory architecture must be evaluated using:

- BRAM utilization.
- Distributed RAM utilization.
- Memory port requirements.
- Read/write latency.
- Address width.
- Buffer reuse.
- Weight access bandwidth.

The configuration's theoretical memory requirements must not be mistaken for actual FPGA resource utilization.

---

# 9. Communication and Host Interface

## 9.1 UART communication

The initial transport configuration is:

| Parameter | Value |
|---|---|
| Protocol | UART |
| Baud rate | 115200 |
| Data bits | 8 |
| Stop bits | 1 |
| Parity | None |
| Payload order | Row-major |
| Byte order | Little-endian |
| Chunk size | 64 bytes |

## 9.2 Packet architecture

The packet protocol contains:

```text
+---------+-------------+----------+
| Sync    | Packet Type | Sequence |
+---------+-------------+----------+
| Payload Length                  |
+---------------------------------+
| Payload                         |
+---------------------------------+
| Checksum                        |
+---------------------------------+
```

Initial packet types:

| Type | Description |
|---|---|
| 1 | Image |
| 2 | Inference request |
| 3 | Classification result |
| 4 | Status |
| 5 | Error |

## 9.3 Model parameter transfer

The initial configuration uses:

`weight_transfer: false`

This means model weights are not currently expected to be transferred through the UART packet interface.

The first implementation may use generated memory initialization files.

Runtime model loading through UART remains a future extension.

The communication architecture must not assume that image transfer automatically implies model parameter transfer.

## 9.4 Host workflow

```text
Python
  |
Load RGB Image
  |
Preprocess and Resize
  |
Serialize Input
  |
UART Transfer
  |
FPGA Input Memory
  |
Inference Request
  |
FPGA CNN Execution
  |
Classification Result
  |
Python Reconstruction
  |
Compare Against Reference
```

Python must not execute the CNN inference on behalf of the FPGA.

---

# 10. Detailed PH5 Work Packages

PH5 is divided into engineering work packages with measurable acceptance criteria.

## WP00: PH4 Inheritance and Baseline Audit

**Objective:** Preserve the existing PH4 implementation.

Deliverables:

- PH4 inheritance report.
- Reuse matrix.
- PH5 initial directory.
- Verified baseline configuration.

Acceptance criteria:

- PH4 remains buildable.
- PH5 is independent.
- Existing regression tests remain available.

## WP01: Master Configuration System

**Objective:** Establish a centralized configurable architecture.

Tasks:

1. Define the master JSON schema.
2. Implement configuration validation.
3. Implement derived dimension calculations.
4. Generate global Verilog configuration.
5. Generate SystemVerilog layer configuration.
6. Validate layer connectivity.
7. Validate parameter counts.
8. Validate memory requirements.
9. Generate configuration summaries.

Acceptance criteria:

- One authoritative JSON configuration.
- Both generated files match the master JSON.
- Layer count is derived automatically.
- Layer dimensions are consistent.
- Invalid configurations fail before synthesis.

## WP02: Software CNN Baseline

**Objective:** Establish the four-class software model.

Tasks:

1. Establish the dataset.
2. Inspect class distribution.
3. Implement preprocessing.
4. Develop CNN architecture.
5. Train the model.
6. Evaluate test accuracy.
7. Save the checkpoint.
8. Export model metadata.

Acceptance criteria:

- Reproducible training.
- Documented dataset.
- Saved model checkpoint.
- Measured evaluation metrics.
- Exportable model architecture.

## WP03: Model Export and Quantization

**Objective:** Produce hardware-compatible parameters.

Tasks:

1. Extract convolution weights.
2. Extract classifier weights.
3. Extract biases.
4. Define tensor ordering.
5. Implement weight quantization.
6. Implement bias conversion.
7. Implement fixed-point inference.
8. Compare FP32 and integer inference.
9. Generate parameter files.
10. Generate model manifest.

Acceptance criteria:

- Every parameter is exported.
- Parameter counts match configuration.
- Tensor ordering is documented.
- Integer inference is reproducible.
- Quantization error is measured.

## WP04: Model Memory and Parameter Management

**Objective:** Establish reusable parameter storage.

Tasks:

1. Define weight addressing.
2. Define bias addressing.
3. Implement parameter memory.
4. Implement layer selection.
5. Support generated initialization files.
6. Verify parameter addresses.
7. Verify memory capacity.

Acceptance criteria:

- All layer parameters are independently addressable.
- No parameter address exceeds its allocated range.
- Memory contents match exported model parameters.

## WP05: Multichannel Convolution

**Objective:** Extend the existing convolution engine.

Tasks:

1. Support multiple input channels.
2. Support multiple output channels.
3. Implement channel accumulation.
4. Implement configurable kernel dimensions.
5. Integrate bias addition.
6. Verify output dimensions.
7. Compare against the software reference.

Acceptance criteria:

- All four convolution configurations are supported.
- Intermediate convolution outputs match the reference.
- Accumulation and overflow behavior are verified.

## WP06: Layer Scheduling and Feature Memory

**Objective:** Execute multiple convolution layers sequentially.

Tasks:

1. Implement layer configuration loading.
2. Implement layer scheduler.
3. Implement feature-map addressing.
4. Implement reusable feature buffers.
5. Implement layer transitions.
6. Verify buffer reuse.

Acceptance criteria:

- Multiple layers execute sequentially.
- Input and output feature maps are correctly addressed.
- Intermediate results match the software reference.

## WP07: Activation and Pooling

**Objective:** Implement configurable post-processing.

Tasks:

1. Implement ReLU.
2. Implement max pooling.
3. Integrate activation and pooling into layer execution.
4. Verify output dimensions.
5. Compare intermediate feature maps.

Acceptance criteria:

- ReLU matches the reference.
- MaxPool matches the reference.
- Layer dimensions remain consistent.

## WP08: Classifier and Argmax

**Objective:** Implement final classification.

Tasks:

1. Implement feature flattening.
2. Implement fully connected MAC operations.
3. Implement classifier bias.
4. Implement class-score output.
5. Implement argmax.
6. Verify predicted class.

Acceptance criteria:

- Four class scores are generated.
- Scores match the integer reference.
- Predicted class matches the software model.

## WP09: Packet and Input Integration

**Objective:** Connect host communication with inference hardware.

Tasks:

1. Integrate packet controller.
2. Integrate input memory.
3. Implement image packet handling.
4. Implement inference request handling.
5. Implement classification result transmission.
6. Validate invalid packets.

Acceptance criteria:

- Image data reaches FPGA memory.
- Inference can be initiated.
- Classification results return correctly.

## WP10: Complete Multilayer Inference

**Objective:** Integrate all CNN components.

Tasks:

1. Integrate layer scheduler.
2. Integrate parameter memory.
3. Integrate feature-map buffers.
4. Integrate convolution.
5. Integrate activation and pooling.
6. Integrate classifier.
7. Integrate argmax.
8. Verify complete inference.

Acceptance criteria:

- Complete five-layer inference executes.
- Intermediate results match the reference.
- Final class scores match the reference.
- Predicted class matches the reference.

## WP11: Synthesis and Optimization

**Objective:** Evaluate the design on the Spartan-7.

Tasks:

1. Run synthesis.
2. Evaluate LUT utilization.
3. Evaluate FF utilization.
4. Evaluate DSP utilization.
5. Evaluate BRAM utilization.
6. Perform timing analysis.
7. Optimize critical paths.
8. Investigate controlled parallelism.

Acceptance criteria:

- Synthesis succeeds.
- Timing constraints are met.
- Resource utilization is documented.
- Implementation results are reproducible.

## WP12: PH5 Closure

**Objective:** Complete and document the functional accelerator.

Deliverables:

- Final architecture documentation.
- Verified model export.
- Verified RTL.
- Software reference.
- Verification reports.
- Synthesis reports.
- Implementation reports.
- PH5 merge report.

Acceptance criteria:

- Complete inference pipeline works.
- Numerical comparison passes.
- Hardware results are documented.
- All mandatory PH5 deliverables are available.

---

# 11. Verification Architecture

## 11.1 Verification levels

Verification is divided into four levels.

| Level | Scope |
|---|---|
| Unit | Individual RTL modules |
| Layer | Complete CNN layer |
| Network | Complete multilayer CNN |
| Integration | Host-to-FPGA inference |

## 11.2 Intermediate verification

Each layer must be independently verifiable.

The expected verification sequence is:

```text
Input Image
    |
Conv1 Reference
    |
Conv1 RTL Comparison
    |
Conv2 Reference
    |
Conv2 RTL Comparison
    |
Conv3 Reference
    |
Conv3 RTL Comparison
    |
Conv4 Reference
    |
Conv4 RTL Comparison
    |
Classifier Comparison
    |
Final Prediction Comparison
```

This allows errors to be localized to a particular layer.

## 11.3 Numerical acceptance

The primary numerical target is exact integer agreement between the FPGA and the fixed-point software reference.

Verification must cover:

- Convolution accumulation.
- Bias addition.
- ReLU.
- Pooling.
- Feature-map addressing.
- Fully connected computation.
- Class scores.
- Argmax.

The floating-point model is used for accuracy evaluation.

The integer model is the hardware numerical reference.

---

# 12. Performance and Resource Evaluation

The FPGA implementation must be evaluated using measured results.

Important metrics:

| Metric | Purpose |
|---|---|
| LUT | Logic utilization |
| FF | Register utilization |
| DSP | Multiplier utilization |
| BRAM | Block memory utilization |
| WNS | Timing margin |
| Inference cycles | Execution cost |
| Inference latency | End-to-end hardware latency |
| Throughput | Inferences per unit time |
| Power | Optional power evaluation |

The current model requires approximately 2.51 million MAC operations per inference.

A sequential MAC architecture will require multiple clock cycles per inference.

The actual cycle count depends on:

- MAC scheduling.
- Memory latency.
- Feature-map access.
- Weight access.
- Control overhead.
- Pooling implementation.

Performance must be measured rather than estimated from MAC count alone.

---

# 13. PH5 and PH6 Scope

## 13.1 PH5: Functional Multilayer CNN Accelerator

PH5 includes:

| Feature | PH5 target |
|---|---|
| Centralized configuration | Complete |
| Five-layer software architecture | Established |
| RGB input | Supported in software |
| Fixed-point model export | Implement |
| Model parameter memory | Implement |
| Multichannel convolution | Implement |
| Layer scheduling | Implement |
| Feature-map memory | Implement |
| ReLU | Implement |
| Max pooling | Implement |
| Fully connected classifier | Implement |
| Argmax | Implement |
| UART image transfer | Integrate |
| Classification result | Integrate |
| Software/FPGA comparison | Complete |
| Synthesis and resource analysis | Complete |

## 13.2 PH6: Physical Classification Demonstration

PH6 focuses on final physical demonstration and reproducibility.

| Feature | PH6 target |
|---|---|
| Physical multilayer inference | Demonstrate |
| Jupyter image-transfer workflow | Finalize |
| Model loading workflow | Finalize |
| Classification result reception | Demonstrate |
| End-to-end prediction comparison | Demonstrate |
| Final performance measurement | Complete |
| Demonstration documentation | Complete |

PH5 establishes the functional accelerator.

PH6 establishes the final reproducible physical demonstration.

Physical testing may still be used during PH5 development.

---

# 14. PH5 Milestone Schedule

The schedule follows engineering dependencies.

| Milestone | Work package | Expected outcome |
|---|---|---|
| M0 | WP00 | PH4 inheritance closed |
| M1 | WP01 | Configuration system operational |
| M2 | WP02 | Software CNN baseline established |
| M3 | WP03 | Quantized model exported |
| M4 | WP04 | Parameter memory operational |
| M5 | WP05 | Multichannel convolution verified |
| M6 | WP06 | Layer scheduling verified |
| M7 | WP07 | Activation and pooling verified |
| M8 | WP08 | Classifier and argmax verified |
| M9 | WP09 | Communication integrated |
| M10 | WP10 | Complete multilayer inference |
| M11 | WP11 | Synthesis and optimization |
| M12 | WP12 | PH5 closure |

Software ML and hardware development should progress in parallel.

The software model should not wait for complete hardware implementation.

Likewise, hardware development should not wait for further model accuracy optimization once a reproducible quantized reference is available.

---

# 15. Learning Objectives

PH5 is a transition from basic digital design into computer architecture and hardware acceleration.

| Subject | Expected learning outcome |
|---|---|
| CNN architecture | Understand feature extraction and classification |
| Training | Understand loss, backpropagation and optimization |
| Quantization | Understand fixed-point model conversion |
| Fixed-point arithmetic | Understand scaling, rounding and saturation |
| Multichannel convolution | Understand CNN computation |
| MAC architecture | Understand resource sharing and parallelism |
| Memory architecture | Understand feature-map and weight storage |
| Hardware scheduling | Understand layer orchestration |
| RTL verification | Validate hardware against mathematical references |
| FPGA optimization | Evaluate resource and timing trade-offs |
| Computer architecture | Understand throughput, latency and data movement |

The goal is not simply to make the design work.

The goal is to understand the architecture and its engineering trade-offs.

---

# 16. PH5 Definition of Done

PH5 can be considered complete when all mandatory conditions below are satisfied.

## Configuration

- [ ] Master JSON is authoritative.
- [ ] Python configuration generation works.
- [ ] Global Verilog header generation works.
- [ ] SystemVerilog layer package generation works.
- [ ] Derived dimensions are verified.
- [ ] Layer count is configurable.
- [ ] Invalid configurations are rejected.
- [ ] Generated files match the master configuration.

## Machine learning

- [x] Four-class software architecture established.
- [x] RGB input pipeline established.
- [x] Five-layer CNN architecture established.
- [x] Model checkpoint and export established.
- [x] Quantized software evaluation established.
- [ ] Training reproducibility fully documented.
- [ ] Final dataset provenance and licensing documented.
- [ ] Final model export verified against RTL configuration.

## FPGA hardware

- [ ] Multichannel convolution works.
- [ ] Multiple layers execute sequentially.
- [ ] Intermediate feature maps are stored correctly.
- [ ] ReLU works.
- [ ] Max pooling works.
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

Physical demonstration and final workflow sign-off remain PH6 deliverables.

---

# 17. Final Engineering Direction

PH5 is a substantial increase in complexity compared with PH4.

The current five-layer software model provides a concrete target for hardware development.

The recommended progression is:

**First:** Maintain the configuration system as the single source of truth.

**Second:** Preserve the trained and quantized software model as the numerical reference.

**Third:** Implement model parameter memory.

**Fourth:** Extend the PH4 convolution engine to support multichannel operations.

**Fifth:** Implement feature-map memory and reusable layer scheduling.

**Sixth:** Implement ReLU, pooling and fully connected computation.

**Seventh:** Verify the complete CNN against fixed-point software.

**Eighth:** Optimize the architecture for the Spartan-7.

The final objective is not a Python-controlled image-processing demonstration.

It is an independently operating CNN inference accelerator.

Python prepares data, loads model parameters, initiates inference and verifies results.

The FPGA executes the actual neural-network computation.

## Final PH5 Mission

**Build a configurable, fixed-point, five-layer CNN inference accelerator on the Cmod S7-25 capable of classifying RGB images into Cat, Dog, Deer and Horse, with hardware predictions numerically validated against an independent fixed-point software reference.**

The architecture must remain extensible to different image dimensions, channel counts, kernels, layer configurations and class counts, subject to validated FPGA resource constraints.

**PH4:** Single-layer convolution accelerator.

**PH5:** Configurable multilayer CNN classification accelerator.
