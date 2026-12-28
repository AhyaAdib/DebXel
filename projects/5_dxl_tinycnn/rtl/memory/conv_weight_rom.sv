`timescale 1ns/1ps

`include "dxl_tinycnn_config.vh"

module conv_weight_rom #(
    parameter string WEIGHT_INIT_FILE = "cnn_weights.hex",
    parameter string BIAS_INIT_FILE   = "cnn_biases.hex"
)(
    input  logic clk,
    input  logic rst,

    input  logic [
        (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS)-1 : 0
    ] layer_idx,

    input  logic [
        (
            ((`CNN_TOTAL_WEIGHTS > `CNN_TOTAL_BIASES) ? `CNN_TOTAL_WEIGHTS : `CNN_TOTAL_BIASES) > 1
        ) ? (
            $clog2((`CNN_TOTAL_WEIGHTS > `CNN_TOTAL_BIASES) ? `CNN_TOTAL_WEIGHTS : `CNN_TOTAL_BIASES) - 1
        ) : 0
    ] weight_addr,

    input  logic rd_en,

    output logic signed [`CNN_WEIGHT_BITS-1:0] weight_data,
    output logic weight_valid,
    output logic weight_error
);

    localparam int unsigned WEIGHT_BITS = `CNN_WEIGHT_BITS;
    localparam int unsigned BIAS_BITS   = `CNN_BIAS_BITS;
    localparam int unsigned PARAM_BITS  = (WEIGHT_BITS > BIAS_BITS) ? WEIGHT_BITS : BIAS_BITS;

    logic signed [PARAM_BITS-1:0] param_data;
    logic param_valid;
    logic param_error;

    // Reusable parameter manager (weight-only mode)
    cnn_param_manager #(
        .WEIGHT_INIT_FILE(WEIGHT_INIT_FILE),
        .BIAS_INIT_FILE(BIAS_INIT_FILE)
    ) u_param_manager (
        .clk(clk),
        .rst(rst),

        .layer_idx(layer_idx),
        .param_is_bias(1'b0),
        .local_addr(weight_addr),
        .rd_en(rd_en),

        .param_data(param_data),
        .param_valid(param_valid),
        .param_error(param_error)
    );

    // Weight output
    always_comb begin
        weight_data  = param_data[WEIGHT_BITS-1:0];
        weight_valid = param_valid && !param_error;
        weight_error = param_error;
    end

endmodule
