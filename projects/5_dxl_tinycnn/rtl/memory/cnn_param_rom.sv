`timescale 1ns/1ps

`include "dxl_tinycnn_config.vh"

module cnn_param_rom #(
    parameter string WEIGHT_INIT_FILE = "cnn_weights.hex",
    parameter string BIAS_INIT_FILE   = "cnn_biases.hex"
)(
    input  logic clk,
    input  logic rst,

    // Weight memory interface
    input  logic weight_rd_en,
    input  logic [
        (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS)-1 : 0
    ] weight_addr,
    output logic signed [`CNN_WEIGHT_BITS-1:0] weight_data,
    output logic weight_valid,

    // Bias memory interface
    input  logic bias_rd_en,
    input  logic [
        (`CNN_TOTAL_BIASES > 1) ? $clog2(`CNN_TOTAL_BIASES)-1 : 0
    ] bias_addr,
    output logic signed [`CNN_BIAS_BITS-1:0] bias_data,
    output logic bias_valid
);

    localparam int unsigned WEIGHT_DEPTH = (`CNN_TOTAL_WEIGHTS > 0) ? `CNN_TOTAL_WEIGHTS : 1;
    localparam int unsigned BIAS_DEPTH   = (`CNN_TOTAL_BIASES   > 0) ? `CNN_TOTAL_BIASES   : 1;

    localparam int unsigned WEIGHT_ADDR_W = (WEIGHT_DEPTH > 1) ? $clog2(WEIGHT_DEPTH) : 1;
    localparam int unsigned BIAS_ADDR_W   = (BIAS_DEPTH   > 1) ? $clog2(BIAS_DEPTH)   : 1;

    // Flat memory arrays
    logic signed [`CNN_WEIGHT_BITS-1:0] weight_mem [0:WEIGHT_DEPTH-1];
    logic signed [`CNN_BIAS_BITS-1:0]   bias_mem   [0:BIAS_DEPTH-1];

    integer i;

    // Memory initialization
    initial begin
        for (i = 0; i < WEIGHT_DEPTH; i = i + 1) begin
            weight_mem[i] = '0;
        end

        for (i = 0; i < BIAS_DEPTH; i = i + 1) begin
            bias_mem[i] = '0;
        end

        if (WEIGHT_INIT_FILE != "") begin
            $readmemh(WEIGHT_INIT_FILE, weight_mem);
        end

        if (BIAS_INIT_FILE != "") begin
            $readmemh(BIAS_INIT_FILE, bias_mem);
        end
    end

    // Synchronous weight read (1-cycle latency)
    always_ff @(posedge clk) begin
        if (rst) begin
            weight_data  <= '0;
            weight_valid <= 1'b0;
        end else begin
            weight_valid <= 1'b0;
            weight_data  <= '0;

            if (weight_rd_en) begin
                if (weight_addr < WEIGHT_ADDR_W'(WEIGHT_DEPTH)) begin
                    weight_data  <= weight_mem[weight_addr];
                    weight_valid <= 1'b1;
                end
            end
        end
    end

    // Synchronous bias read (1-cycle latency)
    always_ff @(posedge clk) begin
        if (rst) begin
            bias_data  <= '0;
            bias_valid <= 1'b0;
        end else begin
            bias_valid <= 1'b0;
            bias_data  <= '0;

            if (bias_rd_en) begin
                if (bias_addr < BIAS_ADDR_W'(BIAS_DEPTH)) begin
                    bias_data  <= bias_mem[bias_addr];
                    bias_valid <= 1'b1;
                end
            end
        end
    end

endmodule
