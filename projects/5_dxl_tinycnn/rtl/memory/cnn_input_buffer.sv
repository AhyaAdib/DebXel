`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module cnn_input_buffer #(
    parameter int DEPTH      = MAX_IMAGE_PAYLOAD_BYTES, // 3072 (32x32x3 HWC)
    parameter int DATA_WIDTH = 8,
    parameter int ADDR_WIDTH = $clog2(DEPTH)
)(
    input  logic                  clk,
    input  logic                  rst,

    // Staging write port (used while loading / not locked busy)
    input  logic                  wr_en,
    input  logic [ADDR_WIDTH-1:0] wr_addr,
    input  logic [DATA_WIDTH-1:0] wr_data,
    output logic                  wr_ack,
    output logic                  wr_err,

    // Commit / clear / lock controls from cnn_input_controller
    input  logic                  commit_frame,
    input  logic                  invalidate_frame,
    input  logic                  busy_lock,

    // Synchronous read port (used by preload / DMA)
    input  logic                  rd_en,
    input  logic [ADDR_WIDTH-1:0] rd_addr,
    output logic [DATA_WIDTH-1:0] rd_data,
    output logic                  rd_valid,
    output logic                  rd_err,

    // Frame status
    output logic                  frame_valid,
    output logic [ADDR_WIDTH:0]   byte_count,
    output logic                  busy_locked
);

    (* ram_style = "block" *) logic [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    logic                  frame_valid_q;
    logic [ADDR_WIDTH:0]   byte_count_q;
    logic                  busy_lock_q;
    logic                  wr_ack_q;
    logic                  wr_err_q;
    logic [DATA_WIDTH-1:0] rd_data_q;
    logic                  rd_valid_q;
    logic                  rd_err_q;

    wire addr_in_range_wr = (wr_addr < ADDR_WIDTH'(DEPTH));
    wire addr_in_range_rd = (rd_addr < ADDR_WIDTH'(DEPTH));

    always_ff @(posedge clk) begin
        if (rst) begin
            frame_valid_q <= 1'b0;
            byte_count_q  <= '0;
            busy_lock_q   <= 1'b0;
            wr_ack_q      <= 1'b0;
            wr_err_q      <= 1'b0;
            rd_data_q     <= '0;
            rd_valid_q    <= 1'b0;
            rd_err_q      <= 1'b0;
        end else begin
            wr_ack_q   <= 1'b0;
            wr_err_q   <= 1'b0;
            rd_valid_q <= 1'b0;
            rd_err_q   <= 1'b0;

            busy_lock_q <= busy_lock;

            // Invalidate takes priority over commit
            if (invalidate_frame) begin
                frame_valid_q <= 1'b0;
                byte_count_q  <= '0;
            end else if (commit_frame && !busy_lock) begin
                if (byte_count_q == (ADDR_WIDTH + 1)'(DEPTH)) begin
                    frame_valid_q <= 1'b1;
                end else begin
                    frame_valid_q <= 1'b0;
                end
            end

            // Write path: blocked while busy_lock is active
            if (wr_en) begin
                if (busy_lock || !addr_in_range_wr) begin
                    wr_err_q <= 1'b1;
                end else begin
                    mem[wr_addr] <= wr_data;
                    wr_ack_q     <= 1'b1;
                    // Starting a new staging write clears prior committed validity
                    // until the next explicit commit_frame after full frame load.
                    frame_valid_q <= 1'b0;
                    if (byte_count_q < (ADDR_WIDTH + 1)'(DEPTH))
                        byte_count_q <= byte_count_q + 1'b1;
                end
            end

            // Synchronous read path
            if (rd_en) begin
                if (!addr_in_range_rd) begin
                    rd_err_q <= 1'b1;
                end else begin
                    rd_data_q  <= mem[rd_addr];
                    rd_valid_q <= 1'b1;
                end
            end
        end
    end

    assign wr_ack       = wr_ack_q;
    assign wr_err       = wr_err_q;
    assign rd_data      = rd_data_q;
    assign rd_valid     = rd_valid_q;
    assign rd_err       = rd_err_q;
    assign frame_valid  = frame_valid_q;
    assign byte_count   = byte_count_q;
    assign busy_locked  = busy_lock_q;

endmodule
