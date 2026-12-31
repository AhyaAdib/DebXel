`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_activation #(
    parameter int unsigned DATA_BITS = `CNN_ACT_BITS
) (
    input  logic                        clk,
    input  logic                        rst,

    // Input handshake
    input  logic                        in_valid,
    output logic                        in_ready,
    input  logic signed [DATA_BITS-1:0] in_data,
    input  logic [1:0]                  activation_type, // 0: none, 1: ReLU

    // Output handshake
    output logic                        out_valid,
    input  logic                        out_ready,
    output logic signed [DATA_BITS-1:0] out_data,

    // Status
    output logic                        error
);

    localparam logic [1:0] ACT_NONE = 2'd0;
    localparam logic [1:0] ACT_RELU = 2'd1;

    logic                        cfg_valid;
    logic signed [DATA_BITS-1:0] activated_comb;
    logic                        accept_in;

    always_comb begin
        cfg_valid      = (activation_type == ACT_NONE) || (activation_type == ACT_RELU);
        activated_comb = in_data;

        if (activation_type == ACT_RELU) begin
            activated_comb = (in_data < '0) ? '0 : in_data;
        end
    end

    // Can accept a new beat when output register is empty or being consumed this cycle.
    assign in_ready  = !out_valid || out_ready;
    assign accept_in = in_valid && in_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            out_valid <= 1'b0;
            out_data  <= '0;
            error     <= 1'b0;
        end else begin
            error <= 1'b0;

            if (out_valid && out_ready && !accept_in) begin
                out_valid <= 1'b0;
            end

            if (accept_in) begin
                if (cfg_valid) begin
                    out_data  <= activated_comb;
                    out_valid <= 1'b1;
                end else begin
                    error     <= 1'b1;
                    out_valid <= 1'b0;
                end
            end
        end
    end

endmodule
