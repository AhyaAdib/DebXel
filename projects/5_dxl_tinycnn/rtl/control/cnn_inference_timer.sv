`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module cnn_inference_timer #(
    parameter int unsigned CLK_HZ = 12_000_000
)(
    input  logic        clk,
    input  logic        rst,

    // CNN compute lifetime controls (CNN-only; excludes UART RX/TX & preload)
    input  logic        cnn_start,
    input  logic        cnn_busy,
    input  logic        cnn_done,

    // TX status (counter must hold across UART response transmission)
    input  logic        tx_active,

    // Outputs
    output logic        running,
    output logic        frozen,
    output logic        saturated,
    output logic [31:0] cycle_count
);

    logic        running_q;
    logic        frozen_q;
    logic        saturated_q;
    logic [31:0] cycle_count_q;

    // Clear on next start (when not already frozen/holding, or explicitly on start pulse)
    wire start_clears = cnn_start;

    always_ff @(posedge clk) begin
        if (rst) begin
            running_q     <= 1'b0;
            frozen_q      <= 1'b0;
            saturated_q   <= 1'b0;
            cycle_count_q <= 32'd0;
        end else begin
            if (start_clears) begin
                // New inference clears prior count/freeze/saturation and begins counting
                cycle_count_q <= 32'd0;
                saturated_q   <= 1'b0;
                frozen_q      <= 1'b0;
                running_q     <= 1'b1;
            end else if (cnn_done) begin
                // Freeze immediately on CNN completion; hold across TX
                running_q     <= 1'b0;
                frozen_q      <= 1'b1;
            end else if (running_q && cnn_busy) begin
                // Count only active CNN compute cycles (never gated off by tx_active)
                if (cycle_count_q == 32'hFFFF_FFFF) begin
                    saturated_q <= 1'b1;
                end else begin
                    cycle_count_q <= cycle_count_q + 32'd1;
                end
            end else if (!cnn_busy && !frozen_q) begin
                running_q     <= 1'b0;
            end
        end
    end

    assign running     = running_q;
    assign frozen      = frozen_q;
    assign saturated   = saturated_q;
    assign cycle_count = cycle_count_q;

endmodule
