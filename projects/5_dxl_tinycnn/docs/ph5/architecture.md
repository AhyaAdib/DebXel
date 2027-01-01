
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
**Status:** Convolution, scheduling and feature memory implemented (WP06) / compute path completion (WP07) next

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

The active configuration uses seven layers:

- Six convolutional layers.
- One fully connected classifier.

## 1.2 Current software baseline

The active configuration (`config/dxl_tinycnn.json`, profile `lsi_level2_3`) uses RGB images with a 32 × 32 spatial resolution.

The architecture is:

| Layer | Operation | Input | Output |
|---|---|---|---|
| 0 | Conv2D + ReLU | 32×32×3 | 32×32×16 |
| 1 | Conv2D + ReLU + MaxPool | 32×32×16 | 16×16×16 |
| 2 | Conv2D + ReLU | 16×16×16 | 16×16×32 |
| 3 | Conv2D + ReLU + MaxPool | 16×16×32 | 8×8×32 |
| 4 | Conv2D + ReLU | 8×8×32 | 8×8×64 |
| 5 | Conv2D + ReLU + MaxPool | 8×8×64 | 4×4×64 |
| 6 | Fully Connected | 1,024 | 4 |

Current configuration totals:

| Metric | Value |
|---|---:|
| Total weights | 75,952 |
| Total biases | 228 |
| Total parameters | 76,180 |
| Total MACs | 9,883,648 |

Software accuracy for this seven-layer configuration is not yet established by a matching model manifest (see Section 5.5).

The next engineering objective is to complete the compute path in RTL and reproduce the quantized software inference results.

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

```mermaid
flowchart TD
n0["UART RX"] --> n1["Input Frame Handling"]
n1["Input Frame Handling"] --> n2["Streaming Line Buffer"]
n2["Streaming Line Buffer"] --> n3["Convolution Window Generator"]
n3["Convolution Window Generator"] --> n4["MAC Datapath"]
n4["MAC Datapath"] --> n5["Convolution Controller"]
n5["Convolution Controller"] --> n6["Output FIFO"]
n6["Output FIFO"] --> n7["UART TX"]
class n1,n2,n3,n4,n5,n6 fpga
class n0,n7 end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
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

```mermaid
flowchart TD
subgraph PREP["Host computer: Python / Jupyter"]
  direction TB
  IMG["Input Image"] --> PRE["RGB Preprocessing"] --> IQ["Image Quantization"] --> SER["Input Serialization"]
  MOD["CNN Model"] --> EXP["Model Export"] --> WQ["Weight Quantization"] --> MAN["Model Manifest"]
end
SER --> UART(["UART Interface"])
MAN --> UART
subgraph FPGA["FPGA system"]
  direction TB
  PKT["Packet Controller"] --> MGR["Input / Model Manager"] --> SCH["Layer Scheduler"]
  SCH --> FM[("Feature Memory")]
  SCH --> PM[("Parameter Memory<br/>Weights / Biases")]
  subgraph ENG["CNN compute engine"]
    direction TB
    MAC["Reusable MAC Engine"] --> CONV["Convolution Engine"] --> BIAS["Bias Addition"] --> ACT["Activation"] --> POOL["Pooling"]
  end
  FM --> MAC
  PM --> MAC
  POOL --> IFM["Intermediate Feature Map"] --> NEXT["Next CNN Layer"] --> FCL["Fully Connected"] --> ARG["Argmax Engine"] --> RES["Classification Result"] --> OF["Output FIFO"] --> TX["UART TX"]
end
UART --> PKT
TX --> HOST["Host computer"] --> CMP["Software Comparison"] --> ACC["Accuracy / Latency"]
class IMG,PRE,IQ,SER,MOD,EXP,WQ,MAN,HOST,CMP,ACC host
class PKT,MGR,SCH,MAC,CONV,BIAS,ACT,POOL,IFM,NEXT,FCL,ARG,RES,OF,TX fpga
class FM,PM mem
class UART end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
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

For example, `conv1` through `conv6` should use the same reusable convolution hardware with different configuration records.

---

# 4. Master Configuration Architecture

## 4.1 Single source of truth

The authoritative configuration is:

`projects/5_dxl_tinycnn/config/dxl_tinycnn.json`

This file defines the complete project configuration.

Configuration-dependent artifacts must be generated or validated against this source.

```mermaid
flowchart TD
J["dxl_tinycnn.json<br/>Master config"] --> V["Configuration Validator"] --> C["Configuration Compiler"]
C --> P1["Python Config"] --> P2["ML Pipeline"] --> P3["Model Export"]
C --> H1["Verilog VH<br/>Global Config"] --> H2["RTL Modules"] --> H3["Hardware"]
C --> S1["SystemVerilog<br/>Layer Package"] --> S2["Layer Scheduler"] --> S3["Testbench"]
P3 --> VER["Verification"]
H3 --> VER
S3 --> VER
class P1,P2,P3 host
class H1,H2,H3,S1,S2,S3 fpga
class J,VER end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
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

```math
H_{out} =
\left\lfloor
\frac{H_{in}+2P-K_h}{S}
\right\rfloor+1
```

```math
W_{out} =
\left\lfloor
\frac{W_{in}+2P-K_w}{S}
\right\rfloor+1
```

For convolution MAC operations:

```math
MACs =
H_{out}W_{out}C_{out}K_hK_wC_{in}
```

For parameter count:

```math
P =
C_{out}C_{in}K_hK_w+C_{out}
```

The fully connected layer uses:

```math
P = N_{in}N_{out}+N_{out}
```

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

```mermaid
flowchart TD
n0["Dataset"] --> n1["Dataset Exploration"]
n1["Dataset Exploration"] --> n2["Dataset Preprocessing"]
n2["Dataset Preprocessing"] --> n3["CNN Architecture"]
n3["CNN Architecture"] --> n4["Training Experiments"]
n4["Training Experiments"] --> n5["Model Evaluation"]
n5["Model Evaluation"] --> n6["Checkpoint Selection"]
n6["Checkpoint Selection"] --> n7["Weight Export"]
n7["Weight Export"] --> n8["Quantization"]
n8["Quantization"] --> n9["Integer Inference"]
n9["Integer Inference"] --> n10["FPGA Model Export"]
class n1,n2,n3,n4,n5,n6,n7,n8,n9 host
class n0,n10 end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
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

The active architecture is a custom CNN with six convolutional layers followed by one fully connected classifier.

```mermaid
flowchart TD
I["Input<br/>32 × 32 × 3"] --> C1["Conv1: 3 → 16<br/>ReLU"]
C1 -->|"32 × 32 × 16"| C2["Conv2: 16 → 16<br/>ReLU · MaxPool 2×2"]
C2 -->|"16 × 16 × 16"| C3["Conv3: 16 → 32<br/>ReLU"]
C3 -->|"16 × 16 × 32"| C4["Conv4: 32 → 32<br/>ReLU · MaxPool 2×2"]
C4 -->|"8 × 8 × 32"| C5["Conv5: 32 → 64<br/>ReLU"]
C5 -->|"8 × 8 × 64"| C6["Conv6: 64 → 64<br/>ReLU · MaxPool 2×2"]
C6 -->|"4 × 4 × 64"| F["Flatten: 1,024"] --> FCL["Fully Connected: 1,024 → 4"] --> S["Class Scores"] --> A["Argmax"]
class C1,C2,C3,C4,C5,C6,F,FCL,A fpga
class I,S end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

Pooling is configured only after `conv2`, `conv4` and `conv6`.

The architecture is defined by the master JSON configuration.

The model must not rely on individually hardcoded layer definitions in RTL.

## 5.4 Current model statistics

| Layer | Weights | Biases | Parameters | MACs |
|---|---:|---:|---:|---:|
| conv1 | 432 | 16 | 448 | 442,368 |
| conv2 | 2,304 | 16 | 2,320 | 2,359,296 |
| conv3 | 4,608 | 32 | 4,640 | 1,179,648 |
| conv4 | 9,216 | 32 | 9,248 | 2,359,296 |
| conv5 | 18,432 | 64 | 18,496 | 1,179,648 |
| conv6 | 36,864 | 64 | 36,928 | 2,359,296 |
| classifier | 4,096 | 4 | 4,100 | 4,096 |
| **Total** | **75,952** | **228** | **76,180** | **9,883,648** |

The largest feature map contains 16,384 elements (`conv1` and `conv2` convolution outputs).

These values are derived from the current 32 × 32 RGB configuration.

Changing the input resolution or layer topology changes these values.

## 5.5 Current experimental results

No verified accuracy result is recorded yet for the active seven-layer configuration.

The exported manifest `host/model/model_manifest.json` does not match the active configuration:

| Item | Active configuration | Model manifest |
|---|---|---|
| Convolution layers | 6 | 4 |
| Convolution output channels | 16, 16, 32, 32, 64, 64 | 32, 64, 64, 128 |
| Classifier input features | 1,024 | 512 |
| Configuration SHA-256 prefix | `3815b228` | `e7449f7b` |

The manifest reports 85.175% FP32 and 84.95% INT8 test accuracy. These figures describe the manifest's model, not the active configuration, and must not be used as its baseline.

The parameter files in `rtl/memory/param/` have the entry counts of the seven-layer configuration, but their source checkpoint must still be confirmed.

Before physical evaluation, the checkpoint, manifest, parameter files and generated configuration must belong to the same model.

The final acceptance criteria must also include:

- Exact exported parameter verification.
- Integer inference reproducibility.
- Intermediate feature-map comparison.
- Class-score comparison.
- Final prediction comparison.

Software results are a baseline, not proof of FPGA equivalence.

---

# 6. Fixed-Point Numerical Architecture

## 6.1 Numerical pipeline

```mermaid
flowchart TD
n0["PyTorch Floating-Point Model"] --> n1["Model Export"]
n1["Model Export"] --> n2["Weight Quantization"]
n2["Weight Quantization"] --> n3["Bias Quantization"]
n3["Bias Quantization"] --> n4["Integer Parameters"]
n4["Integer Parameters"] --> n5["Fixed-Point Python"]
n5["Fixed-Point Python"] --> n6["Numerical Verification"]
n6["Numerical Verification"] --> n7["FPGA RTL Mapping"]
class n1,n2,n3,n4,n5,n6 host
class n0,n7 end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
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

```mermaid
flowchart LR
O["Output Channel"] --> H["Height"] --> W["Width"] --> I["Input Channel"]
class O,H,W,I mem
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

For a convolution layer:

```math
W \in
\mathbb{Z}^{C_{out}\times K_h\times K_w\times C_{in}}
```

The fully connected layer uses a separate matrix representation.

The classifier weights are stored as:

```math
W_{FC} \in
\mathbb{Z}^{N_{out}\times N_{in}}
```

The current classifier has:

- 1,024 input features.
- 4 output features.
- 4,096 weights.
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

```math
q_{out} =
(acc + 2^{f-1}) >> f
```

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

```math
Output_{FPGA} = Output_{Integer}
```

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

The scheduler must use the generated layer configuration rather than hardcoding individual layer names.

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

The same convolution engine must execute all six convolution layers.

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

```math
O(y,x,o)=
b_o+
\sum_c
\sum_i
\sum_j
X(yS+i-P,xS+j-P,c)
W(o,i,j,c)
```

The implementation must preserve the configured tensor ordering.

Channel accumulation must be completed before applying the output activation.

## 7.5 Feature-map memory

PH5 requires intermediate feature-map storage.

The initial architecture uses two logical feature-map buffers.

```mermaid
flowchart TD
A1[("Feature Map A")] --> L["CNN Layer N"] --> B[("Feature Map B")] --> P["Activation / Pooling"] --> N["CNN Layer N+1"] --> A2[("Feature Map A")]
class L,P,N fpga
class A1,B,A2 mem
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

The buffers must support changing feature-map dimensions between layers.

Double buffering is not initially mandatory.

Memory capacity must be derived from the configured architecture.

The largest feature map in the current model contains 16,384 elements.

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

```math
ReLU(x)=\max(0,x)
```

ReLU can be implemented through sign detection and zero selection.

Activation behavior is configured independently for each layer.

Unsupported activation types must be rejected by the configuration validator.

## 7.8 Pooling hardware

Initial pooling operation:

MaxPool 2 × 2 with stride 2.

```math
P(y,x)=
\max
\begin{pmatrix}
X(2y,2x)\\
X(2y,2x+1)\\
X(2y+1,2x)\\
X(2y+1,2x+1)
\end{pmatrix}
```

The current model applies this pooling operation after `conv2`, `conv4` and `conv6`.

The pooling unit must receive its dimensions from the active layer configuration.

Average pooling remains a possible extension.

## 7.9 Fully connected classifier

The classifier (`rtl/compute/cnn_classifier.sv`, WP07) receives the flattened output of the final pooled feature map.

Current configuration:

```math
4\times4\times64=1024
```

The classifier computes:

```math
y_o=b_o+\sum_{i=0}^{1023}x_iW_{o,i}
```

for four output classes, producing four independent scores.

The classifier needs:

- A feature-map read interface.
- A parameter-manager request interface.
- A MAC interface.
- A class-score output interface.
- Start, busy, done and error control.

Dimensions come from the generated classifier layer configuration, not from hardcoded values. The feature buffer is synchronous, the parameter manager already covers the seven-layer address space, and rounding, saturation and bias behavior follow the `cnn_mac` contract.

## 7.10 Argmax

The argmax engine (`rtl/compute/cnn_argmax.sv`, WP07) selects the largest class score.

```math
class_{predicted}=
\mathrm{argmax}(y_0,y_1,y_2,y_3)
```

Scores are compared as **signed** values. On a tie, the lowest class index wins.

The outputs are the class index, a valid/completion indication and optionally the winning score.

The host software maps the index to:

| Index | Class |
|---|---|
| 0 | Cat |
| 1 | Dog |
| 2 | Deer |
| 3 | Horse |

The complete class-score vector is also retained for the WP08 classification response.

## 7.11 Compute Integration Hierarchy

This subsection elaborates how the existing compute blocks are connected. It does not replace the reusable sequential-MAC architecture defined above.

The initial integration hierarchy is:

```mermaid
flowchart TD
S["cnn_layer_scheduler"] --> E["cnn_conv_engine"]
E --> FB[("cnn_feature_buffer<br/>input feature data")]
E --> PM[("cnn_param_manager<br/>weight / bias data")]
FB --> M["cnn_mac<br/>multiply · accumulate · bias<br/>rounding · saturation"]
PM --> M
M --> E2["cnn_conv_engine<br/>collect completed result"] --> W["Output feature write"]
class S,E,M,E2,W fpga
class FB,PM mem
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

The diagram represents logical ownership and data flow. It does not require every block to be physically instantiated as a direct child in the final RTL hierarchy. The implementation may use wrappers or adapters where required by the existing module interfaces.

### 7.11.1 Responsibility boundaries

| Module | Primary responsibility | Must not become responsible for |
|---|---|---|
| `cnn_layer_scheduler` | Select the active layer, load its generated configuration, start the selected layer operation, and advance the network after completion | Generating every individual convolution tap address or performing arithmetic |
| `cnn_conv_engine` | Execute one configured convolution layer; generate output coordinates, kernel coordinates, channel iteration, and memory requests; coordinate the MAC and collect results | Owning the model parameter storage or duplicating the parameter ROM |
| `cnn_feature_buffer` | Store feature-map values and provide requested input activation data; accept completed output activation writes | Deciding convolution order or performing multiplication |
| `cnn_param_manager` | Translate layer-local weight/bias requests into the model's parameter-memory address space and return parameter data | Performing convolution arithmetic or deciding output coordinates |
| `cnn_param_rom` | Store and return parameter-memory contents according to its memory interface | Interpreting CNN layer semantics |
| `cnn_mac` | Perform the configured multiply-accumulate operation and produce the finalized numerical result | Generating feature-map addresses, weight addresses, or layer schedules |

The scheduler owns **layer-level sequencing**. The convolution engine owns **within-layer sequencing**. The MAC owns **arithmetic state for one output element**. The memory managers own **storage and address translation**.

This separation is important: a new layer should normally require a different configuration record, not a new copy of the convolution datapath.

### 7.11.2 Layer-level control sequence

For a convolution layer, the expected control sequence is:

1. The scheduler selects the layer index and obtains its generated configuration.
2. The scheduler selects the input and output feature-buffer regions assigned to the layer.
3. The scheduler starts the convolution engine and provides the layer configuration and buffer selection.
4. The convolution engine initializes its output-coordinate and kernel-iteration counters.
5. The convolution engine obtains the bias and the required activation/weight operands for the current output element.
6. The convolution engine presents the arithmetic operation to the MAC and observes its input acceptance.
7. The MAC accumulates all products belonging to the current output element.
8. When the final product for that output element has been accepted, the MAC finalizes the result according to the configured numerical contract.
9. The convolution engine captures the completed result and writes it to the selected output feature-buffer region.
10. The convolution engine advances to the next output element.
11. After every output element has been written, the convolution engine asserts layer completion.
12. The scheduler starts the configured post-processing stage, if required, and then advances to the next layer.

The scheduler must not interpret a MAC result as completion of an entire layer. A MAC result represents one completed output element; layer completion occurs only after all required output elements have been generated and stored.

### 7.11.3 Convolution-engine iteration order

The initial sequential implementation uses one reusable MAC datapath. Therefore, the convolution engine must explicitly enumerate the work required for each output element.

The logical loop order is:

```text
for output_y
    for output_x
        for output_channel
            initialize one output accumulation
            for kernel_y
                for kernel_x
                    for input_channel
                        fetch activation
                        fetch weight
                        submit multiply-accumulate
            finalize output element
            write output element
```

The exact counter nesting may be changed during RTL optimization, provided the generated output values and tensor ordering remain identical to the software reference.

The logical reduction for one output element is:

```math
A(y,x,o) =
\sum_{k_y=0}^{K_h-1}
\sum_{k_x=0}^{K_w-1}
\sum_{c=0}^{C_{in}-1}
X(yS+k_y-P_y,\ xS+k_x-P_x,\ c)
W(o,k_y,k_x,c)
```

The bias is associated with the output channel:

```math
A_b(y,x,o)=A(y,x,o)+b_o
```

The output element is finalized only after all products for the current `(y, x, o)` have been accepted and accumulated.

The implementation must not accidentally carry an accumulator value from one output channel or spatial position into the next output element.

### 7.11.4 Input and weight address generation

The initial activation layout is HWC. The convolution weight layout is OHWI, as defined in Section 6.

For a feature map with dimensions `H × W × C`, the flattened HWC activation address is:

```math
addr_X(y,x,c) = (y \times W + x)\times C+c
```

For convolution weights with dimensions `C_out × K_h × K_w × C_in`, the flattened OHWI weight address is:

```math
addr_W(o,k_y,k_x,c) =
(((o \times K_h+k_y)\times K_w+k_x)\times C_{in})+c
```

These equations describe layer-local tensor indexing. They do not define the global parameter-ROM address.

The parameter manager is responsible for translating the layer-local weight index into the correct global parameter address. The convolution engine must not duplicate the global layer-base calculation already owned by `cnn_param_manager`.

The generated layer configuration and exported model manifest must agree on tensor ordering, layer parameter counts, and parameter base ranges.

### 7.11.5 Padding and boundary handling

For a convolution coordinate that falls outside the valid input feature-map dimensions, the activation value is logically zero.

The convolution engine must detect the boundary condition before issuing a feature-buffer read.

For a padded coordinate:

- Do not issue an invalid feature-memory address.
- Supply a zero activation operand to the MAC operation.
- Continue to request the corresponding weight if the selected arithmetic schedule requires the product to be represented as a zero contribution.
- Preserve the configured kernel iteration count and output-coordinate progression.

The implementation may optimize away multiplication by zero only if it preserves the MAC's accumulation and completion semantics.

### 7.11.6 Bias ownership and application point

Bias is applied exactly once per output element.

The bias is selected using the active layer and current output-channel index. It is not re-added for every kernel tap or input channel.

The initial MAC numerical behavior is:

- One accumulation sequence per output element.
- Bias applied once to that output element.
- Round-to-nearest behavior according to the bit-accurate software reference.
- Saturation at the configured output boundary.
- No intermediate rounding after each product unless the software reference explicitly specifies it.

The exact internal placement of bias addition—at accumulation initialization or during finalization—must be consistent with the selected `cnn_mac` implementation and its testbench. Regardless of implementation, the externally observable arithmetic must match the fixed-point reference.

The convolution engine must clearly delimit the first and final contribution of each output element so that the MAC can initialize and finalize its arithmetic state correctly.

### 7.11.7 Synchronous memory response coordination

The feature buffer and parameter memory are synchronous storage resources. A read request and its corresponding data response are separate events.

The convolution engine must therefore distinguish:

1. Request generation.
2. Request acceptance, where the interface provides an acceptance signal.
3. Read-response arrival.
4. Operand capture.
5. MAC input presentation.
6. MAC input acceptance.

The engine must not assume that feature data and parameter data become valid in the same cycle merely because their requests were issued together.

When activation and weight requests are issued concurrently, the engine must track their responses independently. It may submit the MAC operation only when both required operands are available and associated with the same logical tap.

If the selected memory interfaces have different response latencies, the engine must retain the earlier response while waiting for the later one. If either interface can stall, the engine must preserve the request and response state until the transaction is completed.

The implementation must document the actual latency and handshake behavior of each connected module. A fixed one-cycle assumption is valid only when the corresponding RTL interface and implementation guarantee it.

### 7.11.8 MAC transaction boundaries

The MAC processes a sequence of operand transactions belonging to one output element.

Conceptually, each accepted transaction contains:

| Information | Meaning |
|---|---|
| Activation operand | Input feature-map value |
| Weight operand | Current kernel weight |
| First-contribution indication | Starts a new output-element accumulation |
| Final-contribution indication | Marks the final product for the current output element |
| Bias information | Bias associated with the current output channel, applied once according to the MAC contract |

The actual signal names and widths must follow the verified `cnn_mac.sv` interface. This table defines the transaction meaning, not a replacement port declaration.

The convolution engine must obey the MAC's input acceptance behavior. If the MAC is not ready, the engine must hold the current operands and associated control information stable until the transaction is accepted.

The engine must not advance its kernel/channel counters merely because it presented an operand. It advances only after the MAC has accepted that operand.

After the final contribution is accepted, the engine waits for the completed result. It must capture that result before starting or submitting the next output element unless the MAC interface explicitly supports multiple in-flight output contexts.

The initial architecture assumes one active output-element accumulation context.

### 7.11.9 Output feature-map write

After receiving a finalized MAC result, the convolution engine determines the destination address for the current output coordinate and output channel.

For HWC output storage:

```math
addr_Y(y,x,o)=(y \times W_{out}+x)\times C_{out}+o
```

The output write must use the post-arithmetic value produced by the MAC. If activation or pooling is implemented as a separate stage, the convolution engine writes the convolution result to the appropriate intermediate region and allows the post-processing stage to produce the next feature map.

A write is complete only when the feature-buffer interface accepts it. The engine must not increment its output coordinate or declare layer completion before the write has been accepted.

The output write path must preserve signedness and the configured activation data width.

### 7.11.10 Backpressure and transaction stability

All connected modules must have a defined method for handling unavailable data or downstream backpressure.

At minimum:

- A pending read request must not be silently discarded.
- A returned operand must not be overwritten before it is consumed.
- MAC operands and control metadata must remain stable while the MAC cannot accept them.
- A completed MAC result must remain available until the convolution engine captures it.
- An output feature write must remain pending until the feature buffer accepts it.
- The scheduler must not start another layer while the current layer still has outstanding memory or arithmetic transactions.

Where the existing interfaces do not expose `ready`, the module contract must document how request acceptance and response completion are represented. Do not add signal names to RTL documentation as if they already exist when the source interface has not yet been updated.

### 7.11.11 Error and completion behavior

The integration must distinguish normal completion from invalid configuration and memory-address errors.

The following conditions must be detectable:

- Invalid layer index.
- Unsupported layer type.
- Invalid or inconsistent dimensions.
- Weight address outside the active layer's parameter range.
- Bias address outside the active layer's bias range.
- Feature-buffer read or write address outside the allocated region.
- Invalid output dimensions.
- A memory or compute transaction that cannot complete according to the documented interface contract.

On an error, the active operation must stop advancing its logical coordinates. The design must expose an error status to the scheduler or top-level control rather than reporting successful layer completion.

A normal layer-complete indication is asserted only after all output elements have been finalized and all output writes have been accepted.

### 7.11.12 Initial integration state sequence

The following is a conceptual sequence for the first sequential convolution implementation. It is not a requirement to use these exact FSM state names.

```mermaid
flowchart TD
IDLE(["IDLE"]) --> A["LOAD_LAYER_CONFIG"] --> B["INITIALIZE_OUTPUT_COORDINATE"] --> C["REQUEST_BIAS"] --> D["WAIT_BIAS"] --> E["INITIALIZE_KERNEL_ITERATION"] --> F{"CHECK_PADDING"}
F -->|"padded coordinate"| Z["SUPPLY_ZERO_ACTIVATION"]
F -->|"valid coordinate"| RA["REQUEST_ACTIVATION"] --> WA["WAIT_ACTIVATION"]
Z --> RW["REQUEST_WEIGHT"]
WA --> RW
RW --> WW["WAIT_WEIGHT"] --> SM["SUBMIT_MAC_OPERAND"] --> MA["WAIT_MAC_ACCEPT"] --> T{"more taps?"}
T -->|yes| F
T -->|no| MR["WAIT_MAC_RESULT"] --> CR["CAPTURE_MAC_RESULT"] --> WO["WRITE_OUTPUT"] --> OA["WAIT_OUTPUT_ACCEPT"] --> AO["ADVANCE_OUTPUT"] --> M{"more outputs?"}
M -->|yes| NX["INITIALIZE NEXT_OUTPUT"]
M -->|no| LD["LAYER_DONE"] --> RS(["RETURN_TO_SCHEDULER"])
NX --> C
class A,B,C,D,E,Z,RA,WA,RW,WW,SM,MA,MR,CR,WO,OA,AO,NX,LD fpga
class F,T,M mem
class IDLE,RS end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

The actual implementation may overlap independent memory requests or simplify states after the interface contracts are verified. Correct transaction association and numerical behavior take priority over minimizing the number of FSM states.

---

## 7.12 Module Integration Contracts

This section records the expected behavioral contracts between the principal modules. It is intentionally interface-oriented without prematurely freezing exact port names, widths, or package members.

### 7.12.1 `cnn_layer_scheduler` to `cnn_conv_engine`

The scheduler provides the active layer context and a start event. The context must contain, directly or through a stable configuration index:

- Layer index and layer type.
- Input height and width.
- Input channel count.
- Output height and width.
- Output channel count.
- Kernel height and width.
- Stride and padding.
- Input and output feature-buffer selection or base address.
- Weight and bias layer identity.
- Arithmetic and post-processing configuration required by the selected operation.

The convolution engine returns:

- Busy or active status.
- Layer completion.
- Error status and, where supported, an error code.

The scheduler must keep the layer context stable for the duration of the operation unless the interface explicitly supports configuration handshaking.

The scheduler must not modify the active layer index while the convolution engine is still processing that layer.

### 7.12.2 `cnn_conv_engine` to `cnn_feature_buffer`

The convolution engine requests activation values using an HWC layer-local address or a clearly documented buffer-relative address.

The feature buffer is responsible for mapping the selected logical buffer and address to its physical storage.

The interface contract must define:

- Read request semantics.
- Read-response validity.
- Read data width and signedness.
- Read latency.
- Write request semantics.
- Write acceptance behavior.
- Buffer selection or base-address behavior.
- Address range and out-of-range behavior.

The feature buffer must not reinterpret the activation tensor layout. HWC ordering is the agreed initial layout.

### 7.12.3 `cnn_conv_engine` to `cnn_param_manager`

The convolution engine supplies the active layer identity, parameter kind (weight or bias), and layer-local parameter index.

The parameter manager translates this request into the global parameter address space and returns the corresponding parameter value.

The contract must define:

- Layer selection.
- Weight-versus-bias selection.
- Layer-local address width.
- Parameter data width and signedness.
- Read request and response semantics.
- Response-valid behavior.
- Invalid-address indication.
- Whether the manager can accept a new request while a previous response is pending.

The convolution engine must not calculate global weight or bias base addresses independently if that mapping is already implemented by `cnn_param_manager`.

### 7.12.4 `cnn_param_manager` to `cnn_param_rom`

The parameter manager owns the address translation and range validation. The parameter ROM owns the stored parameter contents and synchronous read behavior.

The manager must ensure that a valid global address is presented to the ROM. The ROM returns data according to its documented synchronous read latency.

The integration must preserve the distinction between a valid parameter value of zero and an invalid parameter request. Validity must be represented by the interface status, not inferred from the returned data value.

### 7.12.5 `cnn_conv_engine` to `cnn_mac`

The convolution engine provides the activation and weight operands in the order required by the MAC and identifies the start and end of each output-element accumulation.

The MAC owns the arithmetic behavior:

1. Signed multiplication.
2. Accumulation across all contributions for one output element.
3. Bias application exactly once.
4. Final rounding according to the fixed-point reference.
5. Saturation at the specified output boundary.
6. Result-valid indication.

The convolution engine owns the order in which products are generated. The MAC must not need to know the image coordinates, kernel coordinates, layer name, or global parameter addresses.

The initial design remains a single sequential MAC datapath. Any future multi-lane implementation must preserve this module-level arithmetic contract or define a separately verified replacement contract.

### 7.12.6 Post-processing boundary

The convolution engine produces convolution results. ReLU and pooling remain logically separate operations, consistent with the system architecture in Sections 3 and 7.

The post-processing path must apply operations in the order specified by the active layer configuration:

```mermaid
flowchart TD
n0["Convolution result"] --> n1["Configured activation"]
n1["Configured activation"] --> n2["Configured pooling"]
n2["Configured pooling"] --> n3["Output feature-map storage"]
class n1,n2 fpga
class n0,n3 end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

If an implementation temporarily combines one of these functions into another RTL module for resource or timing reasons, the logical operation order and independent verification requirements remain unchanged.

The scheduler must know whether post-processing is executed inside the layer engine or by a separate module, so that it does not skip or apply an operation twice.

---

## 7.13 Output-Element Lifecycle

The unit of work for the initial convolution engine is one output element identified by:

`(output_y, output_x, output_channel)`

Each output element has a complete lifecycle:

1. Select its output coordinate and channel.
2. Select the bias associated with its output channel.
3. Initialize a fresh MAC accumulation context.
4. Enumerate every kernel position and input channel.
5. Obtain the activation and weight for each contribution.
6. Submit each contribution exactly once.
7. Wait for the MAC to finalize the output.
8. Capture the finalized result.
9. Write the result to the correct output address.
10. Confirm write acceptance.
11. Advance to the next output element.

The lifecycle must be atomic from the scheduler's perspective: the scheduler sees the layer as active until every output element has completed its write.

This definition is also the basis for unit-level and layer-level testbench coverage.

---

## 7.14 Addressing and Tensor-Order Invariants

The following invariants must hold across the software exporter, parameter manager, convolution engine, feature buffer, and verification reference:

| Data | Initial ordering | Addressing owner |
|---|---|---|
| Input image | HWC, row-major | Input controller / input memory |
| Intermediate feature map | HWC | Feature-buffer address interface |
| Convolution weights | OHWI | Parameter exporter and parameter manager |
| Convolution biases | One bias per output channel | Parameter exporter and parameter manager |
| Fully connected weights | Output-feature-major matrix | Classifier parameter access path |
| Class scores | Output-class order | Classifier / output interface |

The address equations in Section 7.11 are layer-local tensor equations. Global parameter offsets remain the responsibility of the parameter manager.

Every address-generation test must include the first, an interior, and the final legal element of each relevant tensor. Tests must also include one address immediately outside the legal range.

A change to tensor ordering is an architectural change and must update the software exporter, parameter manifest, memory initialization, RTL addressing, and golden-vector tests together.

---

## 7.15 Numerical Ownership Across the Compute Path

The arithmetic contract is shared by the software integer reference and the RTL, but each hardware module has a limited responsibility.

| Operation | Owner |
|---|---|
| Activation/weight signed interpretation | Operand interface and MAC |
| Product width and signed product | MAC |
| Accumulator update | MAC |
| Bias selection and addressing | Convolution engine / parameter manager |
| Bias application exactly once | MAC arithmetic contract |
| Final rounding | MAC |
| Final saturation | MAC |
| ReLU | Activation stage |
| Max pooling | Pooling stage |
| Output address generation | Convolution engine / feature-buffer interface |

The exact bit widths and fractional-bit conversions must come from the generated configuration and exported numerical manifest. A module must not independently assume a scale that conflicts with the reference model.

The design must document the width at every boundary:

- Feature-buffer read data.
- Parameter-manager read data.
- MAC activation operand.
- MAC weight operand.
- Product.
- Accumulator.
- Bias operand.
- MAC finalized result.
- Activation output.
- Pooling output.
- Feature-buffer write data.

Signed extension, truncation, rounding, and saturation must be explicit. Implicit width conversion must not be relied upon for numerical correctness.

---

## 7.16 Sequential MAC Scheduling and Future Parallelism

The first integration target is one sequential MAC datapath shared across all output elements and all configured convolution layers.

For one output element, the number of multiply-accumulate contributions is:

```math
N_{MAC,element}=K_h \times K_w \times C_{in}
```

For a complete convolution layer:

```math
N_{MAC,layer}=H_{out}\times W_{out}\times C_{out}\times K_h\times K_w\times C_{in}
```

These equations describe the number of arithmetic contributions. They do not directly equal the number of clock cycles because memory latency, request acceptance, result finalization, and output writes add control overhead.

The initial implementation should prioritize:

- Correct operand ordering.
- Correct accumulator boundaries.
- Correct bias application.
- Correct numerical output.
- Correct memory transaction handling.
- Reproducible layer completion.

Controlled parallelism is a later optimization. It may introduce multiple MAC lanes, parallel operand reads, or pipelined output processing only after the single-MAC implementation has passed its unit and layer-level verification.

Any parallel version must be compared against the sequential baseline for numerical equivalence, resource utilization, timing, and measured inference latency.

---

## 7.17 Verification Boundaries for the Integrated Compute Path

Verification must follow the same responsibility boundaries as the RTL.

| Verification target | Required evidence |
|---|---|
| `cnn_mac` | Signed multiplication, accumulation, first/final contribution, bias once, rounding, saturation, backpressure, result validity |
| `cnn_param_manager` | Layer-local to global address translation, weight/bias selection, range checking, synchronous response behavior |
| `cnn_feature_buffer` | HWC addressing, read latency, write acceptance, buffer selection, boundary behavior |
| `cnn_conv_engine` | Coordinate iteration, OHWI weight selection, HWC activation selection, padding, response alignment, MAC sequencing, output writes |
| `cnn_layer_scheduler` | Configuration selection, start/completion behavior, layer transitions, error propagation |
| Integrated convolution layer | Every output element compared against the fixed-point software reference |
| Multilayer network | Intermediate feature maps and final class scores compared against the reference |

The integrated convolution test must not rely only on the final class prediction. It must inspect intermediate output values so that address, arithmetic, and control errors can be localized.

The testbench must include nontrivial values for activation and weight data. All-zero test vectors alone cannot prove correct address ordering or multiplication.

---

## 7.18 Implementation Order and Integration Gates

The implementation sequence is deliberately incremental:

1. Freeze and verify the existing `cnn_mac` interface and arithmetic contract.
2. Freeze and verify the existing `cnn_param_manager` interface and address semantics.
3. Define and verify the `cnn_feature_buffer` read/write contract, including synchronous read latency.
4. Implement `cnn_conv_engine` against those verified contracts.
5. Verify the convolution engine with controlled memory responses and a self-checking testbench.
6. Integrate the convolution engine with the actual feature buffer and parameter manager.
7. Integrate the layer scheduler and generated layer configuration.
8. Add the activation and pooling path.
9. Add the fully connected classifier and argmax path.
10. Run layer-level and network-level comparisons against the fixed-point software reference.

An integration gate is passed only when the module's interface, behavior, and test evidence are documented. A module compiling successfully is not sufficient evidence of functional correctness.

Exact port names, parameter names, package type names, and widths must be taken from the current repository RTL and generated configuration. This architecture document defines the intended behavior and boundaries; it does not claim that an unverified draft interface already exists in the repository.

---

## 7.19 Architectural Decisions and Non-Goals

The following decisions are retained for the initial PH5 implementation:

- The compute architecture is reusable across configured layers.
- The initial MAC implementation is sequential and resource-shared.
- The convolution engine controls the order of output coordinates and reduction contributions.
- The feature buffer owns activation storage and HWC access.
- The parameter manager owns layer-local to global parameter-address translation.
- The parameter ROM owns parameter contents and synchronous read behavior.
- The MAC owns multiply-accumulate arithmetic, one-time bias application, final rounding, and saturation.
- Activation and pooling remain logically separate post-processing operations.
- The scheduler owns layer-level sequencing and does not perform per-tap address generation.
- The JSON configuration remains the single source of truth.

The following are not required for the first verified implementation:

- Multiple parallel MAC lanes.
- A systolic array.
- Runtime weight loading over UART.
- Overlapped execution of multiple CNN layers.
- Multiple in-flight output-element accumulations.
- A fully pipelined convolution datapath.

These may be explored later, but they must not be assumed by the first sequential implementation.


---

## 7.20 Classifier and Argmax Integration

`cnn_multilayer_controller` already handles pooling ownership and the classifier handoff, but no classification is calculated yet.

```mermaid
flowchart TD
C["cnn_multilayer_controller"] --> S["cnn_layer_scheduler"] --> E["cnn_conv_engine"] --> A["cnn_activation"] --> P["cnn_pooling"] --> FB[("cnn_feature_buffer")]
FB --> CL["cnn_classifier"]
PM[("cnn_param_manager")] --> CL
CL <--> M["cnn_mac"]
CL --> AG["cnn_argmax"] --> R["Class index + class scores"]
class C,S,E,A,P,CL,M,AG fpga
class FB,PM mem
class R end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

After the final pooling stage, the controller must:

1. Preserve the final pooled bank.
2. Start the classifier.
3. Give the classifier feature-memory read access.
4. Route classifier parameter requests through `cnn_param_manager`.
5. Wait for all four class scores.
6. Start argmax and capture the predicted class.
7. Assert sequence completion and expose the results to the output subsystem.

Required interface adjustments:

| Module | Adjustment |
|---|---|
| `cnn_multilayer_controller` | Add classifier and argmax orchestration; move `sequence_done` from the classifier handoff to after argmax |
| `cnn_layer_scheduler` | Preserve the classifier boundary behavior |
| `cnn_feature_buffer` | Classifier reads through controller arbitration (convolution, pooling, classifier) |
| `cnn_param_manager` | Select between convolution and classifier requests; keep address translation |
| `cnn_conv_engine` | Preserve the convolution path |

`cnn_mac` is currently instantiated inside `cnn_conv_engine`. The classifier initially uses its own sequential `cnn_mac` instance, keeping the arithmetic contract identical without arbitration. MAC sharing is reconsidered after WP09 resource measurement.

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

```math
32\times32\times3=3072
```

elements.

At 8 bits per pixel:

```math
3072\text{ bytes}
```

Input data uses HWC ordering.

The image is transmitted in row-major order.

## 8.3 Feature-map memory

The feature-map storage must support all intermediate layers.

Current feature-map sizes:

| Stage | Elements |
|---|---:|
| Input | 3,072 |
| Conv1 output | 16,384 |
| Conv2 output / after pooling | 16,384 / 4,096 |
| Conv3 output | 8,192 |
| Conv4 output / after pooling | 8,192 / 2,048 |
| Conv5 output | 4,096 |
| Conv6 output / after pooling | 4,096 / 1,024 |
| Classifier output | 4 |

The largest feature maps are the `conv1` and `conv2` convolution outputs. `cnn_feature_buffer` currently implements two banks of 16,384 signed INT16 elements.

Feature-map addressing must be generated from the active layer dimensions.

## 8.4 Parameter memory

Current parameter requirements:

| Layer | Parameters |
|---|---:|
| Conv1 | 448 |
| Conv2 | 2,320 |
| Conv3 | 4,640 |
| Conv4 | 9,248 |
| Conv5 | 18,496 |
| Conv6 | 36,928 |
| Classifier | 4,100 |
| Total | 76,180 |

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

| Order | Field |
|:---:|---|
| 1 | Sync |
| 2 | Packet Type |
| 3 | Sequence |
| 4 | Payload Length |
| 5 | Payload |
| 6 | Checksum |

Initial packet types:

| Type | Description |
|---|---|
| 1 | Image |
| 2 | Inference request |
| 3 | Classification result |
| 4 | Status |
| 5 | Error |

### Classification response (proposed)

The response carries diagnostics in addition to the predicted class:

| Order | Field | Representation | Bytes |
|:---:|---|---|---:|
| 1 | Predicted class | Unsigned 8-bit | 1 |
| 2–5 | Class scores 0–3 | Signed INT32 each | 16 |
| 6 | FPGA inference cycles | Unsigned 32-bit | 4 |

The 21-byte payload is little-endian. The payload length encoding, sequence handling and checksum algorithm must be fixed before the packet RTL is written.

Packet definitions come from the master JSON, not from independent RTL constants.

## 9.3 Model parameter transfer

The initial configuration uses:

`weight_transfer: false`

This means model weights are not currently expected to be transferred through the UART packet interface.

The first implementation may use generated memory initialization files.

Runtime model loading through UART remains a future extension.

WP08 uses the initialized parameter memory and does not add runtime model loading.

The communication architecture must not assume that image transfer automatically implies model parameter transfer.

## 9.4 Host workflow

```mermaid
flowchart TD
n0["Python"] --> n1["Load RGB Image"]
n1["Load RGB Image"] --> n2["Preprocess and Resize"]
n2["Preprocess and Resize"] --> n3["Serialize Input"]
n3["Serialize Input"] --> n4["UART Transfer"]
n4["UART Transfer"] --> n5["FPGA Input Memory"]
n5["FPGA Input Memory"] --> n6["Inference Request"]
n6["Inference Request"] --> n7["FPGA CNN Execution"]
n7["FPGA CNN Execution"] --> n8["Classification Result"]
n8["Classification Result"] --> n9["Python Reconstruction"]
n9["Python Reconstruction"] --> n10["Compare Against Reference"]
class n1,n2,n3,n4,n5,n6,n7,n8,n9 host
class n0,n10 end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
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

- All six convolution configurations are supported.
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

## WP07: Complete CNN Compute Path

**Objective:** Complete the seven-layer computation: activation, pooling, classifier, argmax and controller handoff.

### WP07.1 Activation and pooling closure

Reuse `cnn_activation.sv` and `cnn_pooling.sv`; correct only identified problems.

Tasks:

1. Audit the activation interface against the controller.
2. Verify activation configuration comes from the generated package.
3. Audit pooling dimensions, address generation and bank selection.
4. Verify synchronous read handling, backpressure and error propagation.
5. Verify automatic continuation after pooling (`conv2`, `conv4`) and classifier handoff (`conv6`).

| ID | Test case | Expected result |
|---|---|---|
| ACT01 | Positive activation | Input preserved |
| ACT02 | Negative activation | Zero output |
| ACT03 | Zero activation | Zero output |
| ACT04 | Activation bypass | Input preserved |
| ACT05 | Invalid activation type | Error reported |
| ACT06 | Output backpressure | Output remains stable |
| ACT07 | Reset during operation | Clean recovery |
| POL01 | 2×2 maximum | Correct maximum |
| POL02 | Negative values | Correct signed maximum |
| POL03 | Multiple channels | Independent channel results |
| POL04 | Full feature-map pooling | Correct output tensor |
| POL05 | Synchronous read latency | Correct request-response pairing |
| POL06 | Invalid dimensions | Error reported |
| POL07 | Output backpressure | No lost output |
| POL08 | Controller bank ownership | Correct source/destination banks |

### WP07.2 Fully connected classifier

New module: `rtl/compute/cnn_classifier.sv` (Section 7.9).

Execution sequence:

```mermaid
flowchart TD
A(["START"]) --> B["Load classifier config"] --> C["Select output class"] --> D["Initialize accumulation"]
D --> E["Read feature and weight"] --> F["Wait for synchronous responses"] --> G["Multiply and accumulate"]
G --> H{"1,024 features done?"}
H -->|no| E
H -->|yes| I["Apply bias once and finalize score"] --> J{"4 classes done?"}
J -->|no| C
J -->|yes| K(["DONE"])
class B,C,D,E,F,G,I fpga
class H,J mem
class A,K end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

| ID | Test case | Expected result |
|---|---|---|
| CLS01 | Reset | All status cleared |
| CLS02 | Start transaction | Busy asserted |
| CLS03 | First feature read | Correct address |
| CLS04 | Last feature read | Address 1023 |
| CLS05 | First class weights | Correct parameter addresses |
| CLS06 | Last class weights | Correct parameter addresses |
| CLS07 | All four classes | Four independent scores |
| CLS08 | Bias application | Applied exactly once |
| CLS09 | Negative feature values | Correct signed multiplication |
| CLS10 | MAC backpressure | No operand loss |
| CLS11 | Memory latency | Correct operand pairing |
| CLS12 | Invalid configuration | Error asserted |
| CLS13 | Completion | Single done pulse |
| CLS14 | Reset mid-computation | Clean recovery |
| CLS15 | Numerical golden comparison | Matches Python integer reference |

The existing `simulation/testbench/control/tb_cnn_classifier.sv` drives `cnn_multilayer_controller`. The classifier unit testbench must not overwrite it.

### WP07.3 Argmax

New module: `rtl/compute/cnn_argmax.sv` (Section 7.10).

| ID | Test case | Expected result |
|---|---|---|
| ARG01 | Class 0 largest | Index 0 |
| ARG02 | Class 1 largest | Index 1 |
| ARG03 | Class 2 largest | Index 2 |
| ARG04 | Class 3 largest | Index 3 |
| ARG05 | All negative scores | Correct maximum |
| ARG06 | Equal scores | Lowest index |
| ARG07 | INT32 maximum/minimum | Correct signed comparison |
| ARG08 | Reset | Clean state |
| ARG09 | Invalid input/configuration | Error handling |
| ARG10 | Output backpressure, if supported | Stable output |

### WP07.4 Controller integration

Implement Section 7.20 and verify:

- Final pooling completion starts the classifier and preserves the final bank.
- The classifier reads the correct feature map and layer 6 parameters.
- Classifier completion starts argmax and the result reaches the controller.
- `sequence_done` occurs exactly once, with no premature completion.
- Classifier and memory errors propagate.
- Reset during classification recovers cleanly.

Acceptance criteria:

- Activation works for configured layers.
- Pooling works with correct dimensions at all three boundaries.
- The classifier reads all 1,024 features, the correct 4,096 weights and four biases.
- Four class scores match the integer reference.
- Argmax returns the correct class.
- No memory or MAC transaction is lost.
- All unit and integration regressions pass.

Deliverables: RTL, unit testbenches, classifier golden comparison, controller integration regression and WP07 merge report.


#### Additional Notes:

##### Controller Write-Address Alignment (`cnn_multilayer_controller.sv`)
- **Change:** Added a 1-deep activation write-address pipeline (`act_addr_pipe` and `act_addr_valid`) in `rtl/control/cnn_multilayer_controller.sv`, capturing `engine_wr_addr` on the `engine_wr_en && engine_wr_ready` handshake and gating `buffer_wr_addr` during `CTRL_CONV_ACTIVE`.
- **Rationale:** Combinational muxing of `buffer_wr_addr = engine_wr_addr` on `act_out_valid` allowed `layer=0` `bank_b` writes to alias to address `0` during early channel transitions, leaving `bank_b` entries as `X` and triggering `CONV_X` downstream.
- **Invariant:** `input_load_en` (preload into `bank_a` / bank `0`) and `CTRL_POOL_WAIT` (`pool_dst_bank` / `pool_wr_addr`) retain priority muxing; `act_addr_valid` clears on reset or accepted activation writes.

##### Golden Integration Verification (`INT-TB01..20`, Vivado XSim)
- **4-image regression (`imgs=4, repeat=0` + `INT17`):** Exact logits and argmax match across all 4 images (`INT14_IMG0..3`, `INT15_IMG0..3`), single `sequence_done` pulse (`INT16`), error-free completion (`INT20`), and busy preload blocking (`INT17`).
- **Repeat & reset recovery (`imgs=1, repeat=1`):** Deterministic repeat inference (`INT18`, `109714, 35089, -65948, -102324`) and clean mid-run reset recovery (`INT19`), `PASS=10 FAIL=0`, `ovf_seen=0`.
- **Watchdog budget note:** Combined `imgs=4, repeat=1` runs accumulate ~`30.01M` cycles per full inference; set the testbench wall watchdog (`#12000000000` in the cleaned `tb_cnn_classifier.sv`) above the cumulative multi-run horizon.

##### Non-Blocking Tooling Notes
- **`[Wavedata 42-489]` on `golden_images` (196,608 bits):** Remove `golden_images` from saved `.wcfg` wave configs rather than increasing `display_limit`.
- **Debug hygiene:** Temporary `$stop` traps (`WR_X`, `MAC_IN_X`, `MAC_X`) and verbose `[L0_B_WR]` / `[POOL_*]` / `[CLS_DBG]` probes are removed from the sign-off testbench.


## WP08: Packet, Input and Output System Integration

**Objective:** Connect the completed accelerator to Python/Jupyter through the UART packet interface. No CNN arithmetic changes.

```mermaid
flowchart TD
RX["UART RX"] --> PC["Packet controller"] --> IC["Input controller"] --> IM[("Input memory")] --> MC["CNN multilayer controller"] --> CP["Complete CNN compute path"] --> RC["Result capture"] --> OP["Output packet controller"] --> FIFO["TX FIFO"] --> TX["UART TX"]
class PC,IC,MC,CP,RC,OP,FIFO fpga
class IM mem
class RX,TX end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

Tasks:

1. **Packet controller:** sync detection, type decoding, sequence tracking, payload-length and checksum validation, accept/reject and error reporting.
2. **Input memory:** store exactly 3,072 RGB bytes in HWC order, reject short or oversized frames, and assert image-ready only after complete reception. Keep it separate from the feature-map buffer.
3. **Preload path:** verify how input memory connects to the controller's `input_load_*` interface and feature-buffer preload.
4. **Inference command:** start only after a valid image and a valid request; reject or defer requests while busy.
5. **Output subsystem:** capture the result, count inference cycles and send the classification response (Section 9).
6. **Top level:** integrate the multilayer controller. `dxl_uart_cnn_top.v` still implements the older direct UART-to-convolution path.

| Test group | Verification |
|---|---|
| Packet RX | Sync, header, sequence, payload length |
| Packet integrity | Valid and invalid checksum |
| Input | Correct RGB storage |
| Input errors | Short, long and malformed packets |
| Inference command | Correct start behavior |
| Busy handling | Reject or defer overlapping requests |
| Output | Correct class-score serialization |
| TX | FIFO and UART backpressure |
| Error response | Correct error packet |
| Full integration | Image packet → CNN → result packet |

Acceptance criteria:

- A valid image packet is stored as exactly 3,072 bytes with RGB order preserved.
- Invalid packets are rejected.
- Inference starts only after valid input.
- Class index, four scores and cycle count are transmitted correctly.
- The host can reconstruct the response.
- No packet data is dropped or duplicated.

## WP09: Vivado Synthesis and Implementation

**Objective:** Turn the verified WP08 system into a physically implementable design on `xc7s25csga225-1` and generate a bitstream.

Tasks:

1. **Source audit:** RTL file set, compilation order, generated `.vh`/`.sv` dependencies, top-level selection, parameter initialization files (`.hex` defaults versus `.mem` project files), XDC constraints, FPGA part and removal of obsolete top levels. The current `dxl_uart_cnn_top.v` uses macros absent from the generated header, and the project top is `cnn_multilayer_controller`.
2. **Synthesis:** inspect LUT, FF, DSP, BRAM, distributed RAM, inferred latches and critical warnings, especially for the feature buffer, parameter ROM and classifier memory access.
3. **Implementation:** opt, place, physical optimization where appropriate, route, timing analysis, DRC and bitstream generation.
4. **Optimization:** measure the sequential design first, then address memory inference, critical paths, high-fanout signals, muxing and MAC utilization. If it does not fit, reduce resources before adding parallelism.

Acceptance criteria:

- Synthesis completes with no unintended latches or unresolved critical errors.
- Utilization fits the target device and implementation completes.
- Timing constraints are met and DRC is acceptable.
- Bitstream generation succeeds.
- Reports are archived with the exact source and configuration commit.

## WP10: Host Verification and Physical Inference

**Objective:** Demonstrate physical FPGA classification and numerical agreement with the integer reference.

### WP10.1 Jupyter host update

Update the existing host notebook. It reads dimensions, class names, quantization and packet definitions from the project configuration and model manifest, with no duplicated constants.

| Stage | Function |
|---|---|
| 01 | Environment and configuration validation, including manifest hash match |
| 02 | Load model manifest |
| 03 | Load CIFAR test images |
| 04 | RGB preprocessing |
| 05 | Input quantization and serialization |
| 06 | UART connection |
| 07 | Send image packet |
| 08 | Send inference request |
| 09 | Receive classification response |
| 10 | Reconstruct class scores |
| 11 | Compare with integer reference |
| 12 | Calculate accuracy |
| 13 | Generate confusion matrix |
| 14 | Performance diagnostics |
| 15 | Export experiment report |

### WP10.2 Numerical agreement and classification accuracy

For every tested image, compare Python and FPGA class scores and predicted classes.

```math
E_{max}=\max_i|S_{FPGA,i}-S_{Python,i}|
```

```math
Accuracy=\frac{\text{Correct FPGA predictions}}{\text{Total tested images}}\times100\%
```

Numerical agreement (does the FPGA reproduce the reference?) and classification accuracy (does it match the ground-truth label?) are reported separately.

Evaluate a documented test set and report overall and per-class accuracy, confusion matrix, prediction agreement, score error and representative misclassifications.

### WP10.3 Performance diagnostics

| Metric | Measurement |
|---|---|
| Image preprocessing | Python wall-clock time |
| UART transmission | Host-side transfer time |
| FPGA inference | Hardware cycle counter |
| FPGA inference time | Cycles / clock frequency (12 MHz in the active configuration) |
| UART response | Host-side reception time |
| Total latency | End-to-end wall-clock time |
| Throughput | Images per second |

Repeated runs report minimum, average, maximum and standard deviation.

### WP10.4 Physical verification

Test progressively: board initialization, UART, packet integrity, one RGB image, one classification, multiple images, the evaluation subset, then repeated-inference stability. Retain images, expected and received scores, predictions and timing.

Acceptance criteria:

- The bitstream is programmed and the host communicates with the FPGA.
- RGB images are transferred correctly and inference completes.
- Four scores are reconstructed and agree with the integer reference within `verification.maximum_absolute_error`.
- Predicted classes match the integer reference.
- Accuracy and confusion matrix are documented.
- Inference cycles and end-to-end latency are measured.
- The final experiment report is generated.

## PH5 Closure

After WP10, collect the final architecture documentation, verified model export and RTL, software reference, verification, synthesis, implementation and physical results, and the PH5 merge report.

---

# 11. Verification Architecture

## 11.1 Verification levels

Verification is divided into four levels.

| Level | Scope |
|---|---|
| Unit | Individual RTL modules |
| Layer | Complete CNN layer |
| Network | Complete multilayer CNN |
| Integration | Packet interface and host-to-FPGA inference |
| Physical | Programmed board with the updated notebook |

## 11.2 Intermediate verification

Each layer must be independently verifiable.

The expected verification sequence is:

```mermaid
flowchart TD
n0["Input Image"] --> n1["Conv1–Conv6 comparison,<br/>layer by layer"] --> n2["Pooling comparison<br/>after Conv2, Conv4, Conv6"] --> n3["Classifier score comparison"] --> n4["Argmax comparison"] --> n5["Packet response comparison"] --> n6["Physical board comparison"]
class n1,n2,n3,n4,n5 fpga
class n0,n6 end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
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
| End-to-end latency | Host-measured time from preprocessing to received result |
| Throughput | Inferences per unit time |
| Power | Optional power evaluation |

The current model requires approximately 9.88 million MAC operations per inference. At 12 MHz, even an ideal one MAC per cycle would take about 0.82 s; the real sequential design will be slower.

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
| Seven-layer architecture | Configured |
| Multichannel convolution | Implemented |
| Layer scheduling and feature-map memory | Implemented |
| ReLU and max pooling | Verify and close (WP07) |
| Fully connected classifier and argmax | Implement (WP07) |
| UART packet, input and output system | Integrate (WP08) |
| Synthesis, implementation and bitstream | Complete (WP09) |
| Physical inference, accuracy and diagnostics | Demonstrate (WP10) |

## 13.2 PH6: Demonstration and Reproducibility

Physical inference is now a PH5 deliverable (WP10). PH6 focuses on what remains beyond it:

| Feature | PH6 target |
|---|---|
| Jupyter demonstration workflow | Polish and reproduce from a clean setup |
| Model loading workflow | Finalize |
| Demonstration documentation | Complete |

---

# 14. PH5 Milestone Schedule

The schedule follows engineering dependencies. WP07–WP10 are accepted sequentially; documentation and notebook preparation may proceed in parallel.

| Milestone | Work package | Expected outcome |
|---|---|---|
| M0 | WP00 | PH4 inheritance closed |
| M1 | WP01 | Configuration system operational |
| M2 | WP02 | Software CNN baseline established |
| M3 | WP03 | Quantized model exported |
| M4 | WP04 | Parameter memory operational |
| M5 | WP05 | Multichannel convolution verified |
| M6 | WP06 | Layer scheduling and feature memory completed |
| M7 | WP07 | Complete numerical CNN compute path |
| M8 | WP08 | Complete host-to-CNN interface |
| M9 | WP09 | FPGA-ready bitstream |
| M10 | WP10 | Demonstrated physical inference |
| M11 | PH5 Closure | PH5 documented and merged |

```mermaid
flowchart LR
W6["WP06<br/>Scheduling + feature memory"] --> W7["WP07<br/>Compute path"] --> W8["WP08<br/>Packet + I/O"] --> W9["WP09<br/>Synthesis + bitstream"] --> W10["WP10<br/>Physical inference"] --> C["PH5 Closure"]
class W6,W7,W8,W9,W10 fpga
class C end_
classDef host fill:#e8f1ff,stroke:#3b72c4,color:#10233f
classDef fpga fill:#e9f7ec,stroke:#3a8a52,color:#10301a
classDef mem fill:#fff4dc,stroke:#b98218,color:#3d2a05
classDef end_ fill:#f3eafd,stroke:#7b4fb0,color:#27123f
```

Each work package follows three steps:

1. RTL implementation.
2. Testbench development after RTL approval.
3. Verification, corrections and closure.

A work package is not complete merely because its RTL compiles.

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
- [x] Seven-layer CNN architecture configured.
- [ ] Model checkpoint and export match the active seven-layer configuration.
- [ ] Quantized software evaluation recorded for the active configuration.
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
- [ ] Argmax returns the correct class, with signed comparison and lowest-index tie-break.
- [ ] Model parameters are independently addressable.

## Integration

- [ ] Packet protocol works.
- [ ] Image transfer works.
- [ ] Image data reaches compute memory.
- [ ] Inference can be started through the host interface.
- [ ] Class index, four scores and cycle count are returned.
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

## Physical inference

- [ ] Bitstream is programmed on the Cmod S7-25.
- [ ] Physical RGB image classification works.
- [ ] Hardware scores and classes agree with the integer reference.
- [ ] Accuracy, confusion matrix and latency are documented.

Demonstration polish and reproducibility remain PH6 deliverables.

---

# 17. Final Engineering Direction

PH5 is a substantial increase in complexity compared with PH4.

The current seven-layer configuration provides a concrete target for hardware development.

The remaining progression is:

**First:** Close activation and pooling (WP07.1).

**Second:** Build the classifier and argmax and integrate the controller (WP07.2–WP07.4).

**Third:** Integrate the packet, input and output system (WP08).

**Fourth:** Synthesize, implement and generate the bitstream (WP09).

**Fifth:** Update the notebook and verify physical inference (WP10).

Throughout, the master configuration remains the single source of truth and the integer software model remains the numerical reference.

The final objective is not a Python-controlled image-processing demonstration.

It is an independently operating CNN inference accelerator.

Python prepares data, loads model parameters, initiates inference and verifies results.

The FPGA executes the actual neural-network computation.

## Final PH5 Mission

**Build a configurable, fixed-point, seven-layer CNN inference accelerator on the Cmod S7-25 capable of classifying RGB images into Cat, Dog, Deer and Horse, with hardware predictions numerically validated against an independent fixed-point software reference.**

The architecture must remain extensible to different image dimensions, channel counts, kernels, layer configurations and class counts, subject to validated FPGA resource constraints.

**PH4:** Single-layer convolution accelerator.

**PH5:** Configurable multilayer CNN classification accelerator.
