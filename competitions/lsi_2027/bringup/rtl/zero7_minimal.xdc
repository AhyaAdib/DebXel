## ZERO7 minimal experiment constraints

## System clock: 20 MHz
set_property -dict { PACKAGE_PIN B13 IOSTANDARD LVCMOS33 } [get_ports { clk }]
create_clock -name sys_clk -period 50.00 -waveform {0 25} [get_ports { clk }]

## Ordinary LED output
set_property -dict { PACKAGE_PIN R3 IOSTANDARD LVCMOS33 } [get_ports { led }]
