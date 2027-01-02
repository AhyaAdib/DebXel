`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module cnn_input_controller #(
    parameter int IMAGE_BYTES = MAX_IMAGE_PAYLOAD_BYTES, // 3072
    parameter int ADDR_WIDTH  = $clog2(IMAGE_BYTES)
)(
    input  logic                  clk,
    input  logic                  rst,

    // Packet RX stream interface
    input  logic                  pkt_hdr_valid,
    input  logic [7:0]            pkt_type,
    input  logic [7:0]            pkt_seq,
    input  logic [15:0]           pkt_len,
    input  logic                  pkt_payload_valid,
    input  logic [7:0]            pkt_payload_data,
    output logic                  pkt_payload_ready,
    input  logic                  pkt_done,
    input  logic                  pkt_crc_ok,
    input  logic                  pkt_err_valid,
    input  logic [7:0]            pkt_err_code,

    // System busy / inference state
    input  logic                  cnn_busy,
    input  logic                  preload_active,

    // Buffer control & write interface (to cnn_input_buffer)
    output logic                  buf_wr_en,
    output logic [ADDR_WIDTH-1:0] buf_wr_addr,
    output logic [7:0]            buf_wr_data,
    input  logic                  buf_wr_ack,
    input  logic                  buf_wr_err,
    output logic                  buf_commit_frame,
    output logic                  buf_invalidate_frame,
    output logic                  buf_busy_lock,
    input  logic                  buf_frame_valid,
    input  logic [ADDR_WIDTH:0]   buf_byte_count,

    // Scaled INT16 preview / preload stream output (UINT8 -> INT16)
    output logic                  scaled_valid,
    output logic signed [15:0]    scaled_data,
    output logic [ADDR_WIDTH-1:0] scaled_addr,

    // Controller status & error reporting
    output logic                  frame_ready,
    output logic [7:0]            last_seq,
    output logic                  err_valid,
    output logic [7:0]            err_code,
    output logic [7:0]            err_seq
);

    typedef enum logic [1:0] {
        CTRL_IDLE      = 2'd0,
        CTRL_RECEIVING = 2'd1,
        CTRL_COMMIT    = 2'd2,
        CTRL_REJECT    = 2'd3
    } ctrl_state_t;

    ctrl_state_t           state_q;
    logic [15:0]           rx_count_q;
    logic [7:0]            active_seq_q;
    logic                  active_is_image_q;
    logic                  buf_wr_en_q;
    logic [ADDR_WIDTH-1:0] buf_wr_addr_q;
    logic [7:0]            buf_wr_data_q;
    logic                  commit_q;
    logic                  invalidate_q;
    logic                  scaled_valid_q;
    logic signed [15:0]    scaled_data_q;
    logic [ADDR_WIDTH-1:0] scaled_addr_q;
    logic                  err_valid_q;
    logic [7:0]            err_code_q;
    logic [7:0]            err_seq_q;
    logic [7:0]            last_seq_q;

    wire locked       = (cnn_busy === 1'b1) || (preload_active === 1'b1);
    wire wr_err_fault = (buf_wr_err === 1'b1);

    assign buf_busy_lock        = locked;
    assign pkt_payload_ready    = (state_q == CTRL_RECEIVING) && !locked && !wr_err_fault;
    assign buf_wr_en            = buf_wr_en_q;
    assign buf_wr_addr          = buf_wr_addr_q;
    assign buf_wr_data          = buf_wr_data_q;
    assign buf_commit_frame     = commit_q;
    assign buf_invalidate_frame = invalidate_q;
    assign scaled_valid         = scaled_valid_q;
    assign scaled_data          = scaled_data_q;
    assign scaled_addr          = scaled_addr_q;
    assign frame_ready          = (buf_frame_valid === 1'b1) && !locked;
    assign last_seq             = last_seq_q;
    assign err_valid            = err_valid_q;
    assign err_code             = err_code_q;
    assign err_seq              = err_seq_q;

    always_ff @(posedge clk) begin
        if (rst) begin
            state_q           <= CTRL_IDLE;
            rx_count_q        <= 16'd0;
            active_seq_q      <= 8'h00;
            active_is_image_q <= 1'b0;
            buf_wr_en_q       <= 1'b0;
            buf_wr_addr_q     <= '0;
            buf_wr_data_q     <= 8'h00;
            commit_q          <= 1'b0;
            invalidate_q      <= 1'b0;
            scaled_valid_q    <= 1'b0;
            scaled_data_q     <= 16'sd0;
            scaled_addr_q     <= '0;
            err_valid_q       <= 1'b0;
            err_code_q        <= 8'h00;
            err_seq_q         <= 8'h00;
            last_seq_q        <= 8'h00;
        end else begin
            buf_wr_en_q    <= 1'b0;
            commit_q       <= 1'b0;
            invalidate_q   <= 1'b0;
            scaled_valid_q <= 1'b0;
            err_valid_q    <= 1'b0;

            if (pkt_err_valid) begin
                invalidate_q      <= 1'b1;
                err_valid_q       <= 1'b1;
                err_code_q        <= pkt_err_code;
                err_seq_q         <= pkt_seq;
                rx_count_q        <= 16'd0;
                active_is_image_q <= 1'b0;
                state_q           <= CTRL_IDLE;
            end else begin
                case (state_q)
                    CTRL_IDLE: begin
                        // Allow entering RECEIVING either on explicit pkt_hdr_valid
                        // OR on the first streaming payload beat of a PKT_TYPE_IMAGE.
                        if (pkt_hdr_valid && (pkt_type == PKT_TYPE_IMAGE)) begin
                            active_seq_q <= pkt_seq;
                            if (locked) begin
                                err_valid_q <= 1'b1;
                                err_code_q  <= ERR_BUSY;
                                err_seq_q   <= pkt_seq;
                                state_q     <= CTRL_IDLE;
                            end else if (pkt_len != 16'(IMAGE_BYTES)) begin
                                invalidate_q <= 1'b1;
                                err_valid_q  <= 1'b1;
                                err_code_q   <= ERR_INVALID_LENGTH;
                                err_seq_q    <= pkt_seq;
                                state_q      <= CTRL_IDLE;
                            end else begin
                                invalidate_q      <= 1'b1;
                                rx_count_q        <= 16'd0;
                                active_is_image_q <= 1'b1;
                                state_q           <= CTRL_RECEIVING;
                            end
                        end else if (!locked && !wr_err_fault &&
                                   (pkt_type == PKT_TYPE_IMAGE) &&
                                   (pkt_len == 16'(IMAGE_BYTES)) &&
                                   pkt_payload_valid) begin
                            active_seq_q      <= pkt_seq;
                            active_is_image_q <= 1'b1;
                            invalidate_q      <= 1'b1;
                            buf_wr_en_q       <= 1'b1;
                            buf_wr_addr_q     <= '0;
                            buf_wr_data_q     <= pkt_payload_data;
                            scaled_valid_q    <= 1'b1;
                            scaled_data_q     <= $signed({8'd0, pkt_payload_data});
                            scaled_addr_q     <= '0;
                            rx_count_q        <= 16'd1;
                            state_q           <= CTRL_RECEIVING;
                        end
                    end

                    CTRL_RECEIVING: begin
                        if (locked) begin
                            invalidate_q      <= 1'b1;
                            err_valid_q       <= 1'b1;
                            err_code_q        <= ERR_BUSY;
                            err_seq_q         <= active_seq_q;
                            rx_count_q        <= 16'd0;
                            active_is_image_q <= 1'b0;
                            state_q           <= CTRL_IDLE;
                        end else begin
                            if (pkt_payload_valid && pkt_payload_ready) begin
                                if (rx_count_q < 16'(IMAGE_BYTES)) begin
                                    buf_wr_en_q    <= 1'b1;
                                    buf_wr_addr_q  <= ADDR_WIDTH'(rx_count_q);
                                    buf_wr_data_q  <= pkt_payload_data;
                                    scaled_valid_q <= 1'b1;
                                    scaled_data_q  <= $signed({8'd0, pkt_payload_data});
                                    scaled_addr_q  <= ADDR_WIDTH'(rx_count_q);
                                    rx_count_q     <= rx_count_q + 16'd1;
                                end else begin
                                    invalidate_q <= 1'b1;
                                    err_valid_q  <= 1'b1;
                                    err_code_q   <= ERR_INVALID_LENGTH;
                                    err_seq_q    <= active_seq_q;
                                    state_q      <= CTRL_IDLE;
                                end
                            end

                            if (pkt_done) begin
                                if (!pkt_crc_ok) begin
                                    invalidate_q <= 1'b1;
                                    err_valid_q  <= 1'b1;
                                    err_code_q   <= ERR_CRC_MISMATCH;
                                    err_seq_q    <= active_seq_q;
                                    rx_count_q   <= 16'd0;
                                    state_q      <= CTRL_IDLE;
                                end else if (rx_count_q != 16'(IMAGE_BYTES)) begin
                                    invalidate_q <= 1'b1;
                                    err_valid_q  <= 1'b1;
                                    err_code_q   <= ERR_INVALID_LENGTH;
                                    err_seq_q    <= active_seq_q;
                                    rx_count_q   <= 16'd0;
                                    state_q      <= CTRL_IDLE;
                                end else begin
                                    state_q <= CTRL_COMMIT;
                                end
                            end
                        end
                    end

                    CTRL_COMMIT: begin
                        if (locked) begin
                            invalidate_q <= 1'b1;
                            err_valid_q  <= 1'b1;
                            err_code_q   <= ERR_BUSY;
                            err_seq_q    <= active_seq_q;
                            state_q      <= CTRL_IDLE;
                        end else begin
                            commit_q          <= 1'b1;
                            last_seq_q        <= active_seq_q;
                            rx_count_q        <= 16'd0;
                            active_is_image_q <= 1'b0;
                            state_q           <= CTRL_IDLE;
                        end
                    end

                    default: begin
                        state_q <= CTRL_IDLE;
                    end
                endcase
            end
        end
    end

endmodule
