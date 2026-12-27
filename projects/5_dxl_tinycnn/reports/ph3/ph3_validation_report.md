# PH3 Validation Report — 3_dxl_tinycnn

Generated (UTC): 2026-12-21T00:02:48.225713+00:00  
Phase: D3_PH3  |  Version: 0.1.0

> Sobel-X is a **fixed convolution filter, not a trained neural network**.  
> The FPGA only **echoes bytes** (UART RX → FIFO → UART TX). **FPGA convolution is NOT implemented.**

## Verdict

**NOT READY — 1 check(s) FAILED**

| PASS | FAIL | NOT TESTED | SKIPPED |
|---|---|---|---|
| 22 | 1 | 3 | 4 |

## 1. Configuration

- Board / FPGA: Cmod_S7_25 / xc7s25csga225-1 @ 12,000,000 Hz
- Image: 16x16, 1 channel, uint8 (0..255), resize=bilinear
- Source image: `sample.png` SHA-256 `0ab3be0d0b9872e61fd72be38b46024468552a8e90a35817676c5ea27f608f86`
- Kernel: sobel_x 3x3, stride 1, padding 0 (valid), cross-correlation (kernel not flipped)
- Output: 14x14 = 196 elements, signed_int32, little-endian, 784 bytes
- UART: 115200 baud 8N1 (divider 104, actual 115384.6, error +0.160 %), chunk 64 B
- Input payload: 256 bytes, row-major, no header, no checksum

## 2. Numeric contract

- Pixel: unsigned 8-bit; coefficient: signed 8-bit; product range -32640..32385 (16 signed bits)
- Exact accumulator range for this kernel: -1020..1020 (11 signed bits); configured 32 bits
- Rounding: none, overflow: wrap (cannot occur for this kernel), activation: none
- RTL note: zero-extend the uint8 pixel (`{1'b0, pixel}`) before a signed multiply.

## 3. Check results (from the executed notebook)

| WP | Check | Status | Detail |
|---|---|---|---|
| WP01 | JSON contract keys | **PASS** | 13 keys match what the code assumes |
| WP01 | Master configuration | **PASS** | 3_dxl_tinycnn loaded; UART baud error +0.160 % |
| WP01 | RTL header consistency | **NOT TESTED** | 9 match, 0 mismatch, 3 no matching macro name |
| WP02 | Grayscale conversion | **PASS** | shape (494, 406) |
| WP02 | Image loading | **PASS** | WhatsApp Image 2026-12-20 at 8.29.06 PM.jpeg (406, 494) RGB [uploaded] |
| WP02 | Multi-resolution profiles | **PASS** | 8x8, 16x16, 32x32, 64x64 |
| WP02 | Payload length | **PASS** | 256 bytes |
| WP02 | Payload round-trip | **PASS** | reshape(H, W) equals original |
| WP02 | Resize | **PASS** | shape (16, 16) |
| WP02 | Row-major offset formula (all pixels) | **PASS** | 256 pixels checked against row*W+col |
| WP02 | uint8 quantization | **PASS** | range 12..179 |
| WP03 | Pixel address mapping | **PASS** | 4 corners + 15 row transitions |
| WP03 | UART image echo | **NOT TESTED** | RUN_FPGA_ECHO = False |
| WP03 | UART smoke test | **NOT TESTED** | RUN_FPGA_ECHO = False |
| WP04 | Coefficients fit configured width | **PASS** | 8-bit signed |
| WP04 | Exact accumulator range fits configured width | **PASS** | -1020..1020 within 32-bit; overflow impossible for this kernel |
| WP04 | Extreme inputs stay inside exact accumulator range | **PASS** | observed -1020..1020, bound -1020..1020 reached on both sides |
| WP04 | Golden vectors (impl agreement + analytic + int32 lossless) | **PASS** | 6 vectors |
| WP04 | Hand-calculated Sobel-X (=80) | **PASS** | got 80 |
| WP04 | Output payload LE int32 round-trip | **PASS** | 784 bytes |
| WP04 | Output shape | **PASS** | (254, 254) |
| WP04 | Product fits 16-bit signed | **PASS** | range -32640..32385 |
| WP04 | Randomized vectorized vs reference | **PASS** | 8/8 (incl. 'same' padding) |
| WP04 | Vectorized == loop reference (sample image) | **PASS** | max \|diff\| = 0 |
| WP05 | Positive + negative == signed | **PASS** | decomposition identity |
| WP05 | Signed feature map | **FAIL** | range -484..310 |
| WP06 | Echo: byte sweep 0x00-0xFF | **SKIPPED** | optional; RUN_FPGA_EXTENDED = False |
| WP06 | Echo: golden inputs | **SKIPPED** | optional; RUN_FPGA_EXTENDED = False |
| WP06 | Echo: random payload | **SKIPPED** | optional; RUN_FPGA_EXTENDED = False |
| WP06 | Echo: repeat x5 | **SKIPPED** | optional; RUN_FPGA_EXTENDED = False |

## 4. Golden vectors

- `all_zero`: shape (14, 14), min 0, max 0, mean 0.000
- `all_max`: shape (14, 14), min 0, max 0, mean 0.000
- `horizontal_ramp`: shape (14, 14), min 136, max 136, mean 136.000
- `step_pos`: shape (14, 14), min 0, max 1020, mean 145.714
- `step_neg`: shape (14, 14), min -1020, max 0, mean -145.714
- `sample_image`: shape (14, 14), min -438, max 309, mean 4.867
- Saved to `reference/ph3_golden_vectors.npz` (inputs `in_*`, outputs `out_*`, int32).

## 5. FPGA echo evidence

- This run (WP03 image echo): **NOT TESTED**
- Last recorded hardware run: 2026-12-20T05:00:53.532214+00:00, port `/dev/ttyUSB1`, 256 B TX / 256 B RX, 0 mismatches, TX SHA-256 `bdcd45af19604d79...`
- Meaning: byte transport integrity only. It does not demonstrate FPGA convolution.

## 6. Architecture

Two independent paths (the Sobel-X input is the **host** image, not the FPGA-returned bytes):

```text
Host image -> grayscale -> resize -> uint8 -> row-major payload
                                         |-> Path A (FPGA echo): UART -> RX -> FIFO -> TX -> UART -> compare bytes
                                         '-> Path B (reference): Python Sobel-X -> signed int32 feature map -> golden vectors
```

## 7. Known limitations

- FPGA performs UART/FIFO echo only; no sliding window, line buffers, MAC datapath or feature-map output.
- Sobel-X is fixed; no training, no classification (`enable_classification = false`).
- Resizing uses Pillow's area-aware bilinear; it is a host-only step.
- `sample_image` golden vector depends on the image file; its SHA-256 is recorded above.
- RTL header comparison depends on macro names containing the JSON key names (see WP01 results).
- Echo tests use stop-and-wait chunks; FIFO behaviour under back-to-back bursts is untested.

## 8. Remaining work before the next hardware phase

1. Pixel input buffering and sliding-window / line-buffer generation.
2. Signed multiply-accumulate datapath (zero-extended pixel, signed coefficient).
3. Decide accumulator width (11 bits suffice for this kernel; config says 32) and output format.
4. Feature-map output path using the little-endian int32 layout verified above.
5. RTL simulation against `reference/ph3_golden_vectors.npz`, then hardware comparison.
6. Timing and resource utilization analysis.
