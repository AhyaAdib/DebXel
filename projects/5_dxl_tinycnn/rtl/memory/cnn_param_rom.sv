`timescale 1ns/1ps

`include "dxl_tinycnn_config.vh"

module cnn_param_rom #(
    parameter string WEIGHT_INIT_FILE = "rtl/memory/param/cnn_weights.hex",
    parameter string BIAS_INIT_FILE   = "rtl/memory/param/cnn_biases.hex"
)(
    input  logic clk,
    input  logic rst,

    // Weight ROM
    input  logic weight_rd_en,
    input  logic [$clog2(`CNN_TOTAL_WEIGHTS)-1:0] weight_addr,
    output logic signed [`CNN_WEIGHT_BITS-1:0] weight_data,
    output logic weight_valid,

    // Bias ROM
    input  logic bias_rd_en,
    input  logic [$clog2(`CNN_TOTAL_BIASES)-1:0] bias_addr,
    output logic signed [`CNN_BIAS_BITS-1:0] bias_data,
    output logic bias_valid
);

    localparam int unsigned WEIGHT_DEPTH = `CNN_TOTAL_WEIGHTS;
    localparam int unsigned BIAS_DEPTH   = `CNN_TOTAL_BIASES;

    localparam int unsigned WEIGHT_ADDR_W =
        (WEIGHT_DEPTH > 1) ? $clog2(WEIGHT_DEPTH) : 1;

    localparam int unsigned BIAS_ADDR_W =
        (BIAS_DEPTH > 1) ? $clog2(BIAS_DEPTH) : 1;

    (* rom_style = "block" *)
    logic signed [`CNN_WEIGHT_BITS-1:0]
        weight_mem [0:WEIGHT_DEPTH-1];

    (* rom_style = "block" *)
    logic signed [`CNN_BIAS_BITS-1:0]
        bias_mem [0:BIAS_DEPTH-1];

    logic weight_addr_valid;
    logic bias_addr_valid;

    // Address validation
    always_comb begin
        weight_addr_valid = (int'(weight_addr) < int'(WEIGHT_DEPTH));
        bias_addr_valid   = (int'(bias_addr)   < int'(BIAS_DEPTH));
    end

    // Memory initialization
    initial begin
        if (WEIGHT_INIT_FILE != "")
            $readmemh(WEIGHT_INIT_FILE, weight_mem);

        if (BIAS_INIT_FILE != "")
            $readmemh(BIAS_INIT_FILE, bias_mem);
    end

    // Synchronous weight read
    always_ff @(posedge clk) begin
        if (rst) begin
            weight_data  <= '0;
            weight_valid <= 1'b0;
        end else begin
            weight_valid <= weight_rd_en && weight_addr_valid;
            if (weight_rd_en && weight_addr_valid)
                weight_data <= weight_mem[weight_addr];
        end
    end

    // Synchronous bias read
    always_ff @(posedge clk) begin
        if (rst) begin
            bias_data  <= '0;
            bias_valid <= 1'b0;
        end else begin
            bias_valid <= bias_rd_en && bias_addr_valid;
            if (bias_rd_en && bias_addr_valid)
                bias_data <= bias_mem[bias_addr];
        end
    end

endmodule
