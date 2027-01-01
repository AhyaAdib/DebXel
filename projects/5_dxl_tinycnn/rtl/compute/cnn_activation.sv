`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_activation #(
    parameter int unsigned DATA_BITS = `CNN_ACT_BITS
) (
    input  logic                        clk,
    input  logic                        rst,

    // Upstream handshake
    input  logic                        in_valid,
    output logic                        in_ready,
    input  logic signed [DATA_BITS-1:0] in_data,
    input  logic [1:0]                  activation_type, // 0: none, 1: ReLU

    // Downstream handshake
    output logic                        out_valid,
    input  logic                        out_ready,
    output logic signed [DATA_BITS-1:0] out_data,

    // Single-cycle configuration error pulse
    output logic                        error
);

    localparam logic [1:0] ACT_NONE = 2'd0;
    localparam logic [1:0] ACT_RELU = 2'd1;

    logic                        cfg_valid;
    logic signed [DATA_BITS-1:0] relu_data;
    logic signed [DATA_BITS-1:0] activated_data;
    logic                        drain_beat;
    logic                        accept_beat;

    always_comb begin
        cfg_valid = (activation_type == ACT_NONE) || (activation_type == ACT_RELU);
        relu_data = (in_data < $signed('0)) ? '0 : in_data;

        unique case (activation_type)
            ACT_NONE: activated_data = in_data;
            ACT_RELU: activated_data = relu_data;
            default:  activated_data = in_data;
        endcase
    end

    assign in_ready    = !out_valid || out_ready;
    assign drain_beat  = out_valid && out_ready;
    assign accept_beat = in_valid && in_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            out_valid <= 1'b0;
            out_data  <= '0;
            error     <= 1'b0;
        end else begin
            error <= 1'b0;

            if (accept_beat) begin
                if (cfg_valid) begin
                    out_data  <= activated_data;
                    out_valid <= 1'b1;
                end else begin
                    error     <= 1'b1;
                    out_valid <= 1'b0;
                    out_data  <= '0;
                end
            end else if (drain_beat) begin
                out_valid <= 1'b0;
            end
        end
    end

endmodule
