# DebXel TinyCNN Experiment Report

Status: **PASS**

Measured on the FPGA board.

| Parameter | Value |
|---|---|
| profile | extended |
| image_width | 64 |
| image_height | 64 |
| pixel_bits | 8 |
| kernel_width | 3 |
| kernel_height | 3 |
| stride | 1 |
| padding | 0 |
| coefficient_bits | 8 |
| accumulator_bits | 32 |
| output_bits | 32 |
| output_width | 62 |
| output_height | 62 |
| output_pixels | 3844 |
| input_bytes | 4096 |
| output_bytes | 15376 |
| total_outputs | 3844 |
| mismatches | 0 |
| max_absolute_error | 0 |
| mean_absolute_error | 0.0 |
| rmse | 0.0 |
| exact_match | True |

## Timing

- tx: 360.307 ms
- turnaround: 12.409 ms
- rx: 1328.054 ms
- total: 1700.770 ms

## Scope

One image, one kernel, one configuration. This does not show timing closure
or correctness for other inputs.
