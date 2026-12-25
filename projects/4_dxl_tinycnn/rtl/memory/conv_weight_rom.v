`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module conv_weight_rom #(
    parameter integer KERNEL_WIDTH  = `CONVOLUTION_KERNEL_WIDTH,
    parameter integer KERNEL_HEIGHT = `CONVOLUTION_KERNEL_HEIGHT,
    parameter integer COEFF_BITS    = `CONVOLUTION_COEFF_BITS,

    parameter integer TAP_COUNT =
        KERNEL_WIDTH * KERNEL_HEIGHT,

    parameter integer TAP_BITS =
        (TAP_COUNT > 1) ? $clog2(TAP_COUNT) : 1
)(
    input  wire                        clk,
    input  wire                        rst,

    input  wire [TAP_BITS-1:0]         coeff_addr,
    output reg  signed [COEFF_BITS-1:0] coeff_data
);

    // Synchronous read ROM driven by the active generated kernel macros.
    always @(posedge clk) begin
        if (rst) begin
            coeff_data <= {COEFF_BITS{1'b0}};
        end else begin
            case (coeff_addr)
                0: coeff_data <= `CONVOLUTION_KERNEL_COEFF_0_0;
                1: coeff_data <= `CONVOLUTION_KERNEL_COEFF_0_1;
                2: coeff_data <= `CONVOLUTION_KERNEL_COEFF_0_2;
                3: coeff_data <= `CONVOLUTION_KERNEL_COEFF_1_0;
                4: coeff_data <= `CONVOLUTION_KERNEL_COEFF_1_1;
                5: coeff_data <= `CONVOLUTION_KERNEL_COEFF_1_2;
                6: coeff_data <= `CONVOLUTION_KERNEL_COEFF_2_0;
                7: coeff_data <= `CONVOLUTION_KERNEL_COEFF_2_1;
                8: coeff_data <= `CONVOLUTION_KERNEL_COEFF_2_2;
                default: coeff_data <= {COEFF_BITS{1'b0}};
            endcase
        end
    end

endmodule
