# Cmod S7-25 Board Configuration

## FPGA
- Family: Xilinx Spartan-7
- Part: XC7S25CSGA225-1
- Board: Digilent Cmod S7-25
- System clock: 12 MHz

## Clock
- Port: clk
- Package pin: M9
- I/O standard: LVCMOS33
- Period: 83.33 ns

## USB-UART
| FPGA Signal | Pin | Direction |
|---|---|---|
| uart_rx | K15 | Computer -> FPGA |
| uart_tx | L12 | FPGA -> Computer |

## Constraints
- Official reference: Cmod-S7-25-Master.xdc
- Project constraints: 2_dxl_tinycnn.xdc

## Validation
- [x] Master XDC acquired
- [x] Clock pin identified
- [x] UART pins identified
- [ ] Vivado target verified
- [ ] RTL elaboration
- [ ] UART simulation
- [ ] Physical board test
