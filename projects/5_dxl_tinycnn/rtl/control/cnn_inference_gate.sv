`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module cnn_inference_gate #(
    parameter int IMAGE_BYTES = MAX_IMAGE_PAYLOAD_BYTES, // 3072
    parameter int ADDR_WIDTH  = $clog2(IMAGE_BYTES)
)(
    input  logic                  clk,
    input  logic                  rst,

    // Request from packet RX / command dispatcher
    input  logic                  req_valid,
    input  logic [7:0]            req_type,
    input  logic [7:0]            req_seq,

    // Input buffer / controller status
    input  logic                  frame_valid,
    input  logic                  buf_rd_en,
    input  logic                  buf_rd_valid,
    input  logic [7:0]            buf_rd_data,
    output logic                  buf_rd_req,
    output logic [ADDR_WIDTH-1:0] buf_rd_addr,

    // CNN Bank A preload & multilayer controller interface
    input  logic                  input_load_ready,
    input  logic                  cnn_busy,
    input  logic                  cnn_done,
    output logic                  preload_active,
    output logic                  bank_a_wr_en,
    output logic [ADDR_WIDTH-1:0] bank_a_wr_addr,
    output logic signed [15:0]    bank_a_wr_data,
    output logic                  cnn_start,

    // Gate status & error response (no queuing on BUSY / invalid state)
    output logic                  gate_busy,
    output logic                  infer_accepted,
    output logic [7:0]            active_seq,
    output logic                  err_valid,
    output logic [7:0]            err_code,
    output logic [7:0]            err_seq
);

    typedef enum logic [1:0] {
        GATE_IDLE     = 2'd0,
        GATE_PRELOAD  = 2'd1,
        GATE_STARTING = 2'd2,
        GATE_RUNNING  = 2'd3
    } gate_state_t;

    gate_state_t           state_q;
    logic [ADDR_WIDTH:0]   load_idx_q;
    logic                  rd_inflight_q;
    logic [ADDR_WIDTH-1:0] rd_inflight_addr_q;
    logic [7:0]            active_seq_q;
    logic                  start_fired_q;

    logic                  buf_rd_req_q;
    logic [ADDR_WIDTH-1:0] buf_rd_addr_q;
    logic                  bank_a_wr_en_q;
    logic [ADDR_WIDTH-1:0] bank_a_wr_addr_q;
    logic signed [15:0]    bank_a_wr_data_q;
    logic                  cnn_start_q;
    logic                  infer_accepted_q;
    logic                  err_valid_q;
    logic [7:0]            err_code_q;
    logic [7:0]            err_seq_q;

    wire any_busy = (state_q != GATE_IDLE) || cnn_busy || start_fired_q;

    assign buf_rd_req     = buf_rd_req_q;
    assign buf_rd_addr    = buf_rd_addr_q;
    assign preload_active = (state_q == GATE_PRELOAD) || bank_a_wr_en_q;
    assign bank_a_wr_en   = bank_a_wr_en_q;
    assign bank_a_wr_addr = bank_a_wr_addr_q;
    assign bank_a_wr_data = bank_a_wr_data_q;
    assign cnn_start      = cnn_start_q;
    assign gate_busy      = any_busy;
    assign infer_accepted = infer_accepted_q;
    assign active_seq     = active_seq_q;
    assign err_valid      = err_valid_q;
    assign err_code       = err_code_q;
    assign err_seq        = err_seq_q;

    always_ff @(posedge clk) begin
        if (rst) begin
            state_q            <= GATE_IDLE;
            load_idx_q         <= '0;
            rd_inflight_q      <= 1'b0;
            rd_inflight_addr_q <= '0;
            active_seq_q       <= 8'h00;
            start_fired_q      <= 1'b0;
            buf_rd_req_q       <= 1'b0;
            buf_rd_addr_q      <= '0;
            bank_a_wr_en_q     <= 1'b0;
            bank_a_wr_addr_q   <= '0;
            bank_a_wr_data_q   <= 16'sd0;
            cnn_start_q        <= 1'b0;
            infer_accepted_q   <= 1'b0;
            err_valid_q        <= 1'b0;
            err_code_q         <= 8'h00;
            err_seq_q          <= 8'h00;
        end else begin
            buf_rd_req_q     <= 1'b0;
            bank_a_wr_en_q   <= 1'b0;
            cnn_start_q      <= 1'b0;
            infer_accepted_q <= 1'b0;
            err_valid_q      <= 1'b0;

            if (cnn_done) begin
                start_fired_q <= 1'b0;
            end

            // Reject duplicate / concurrent INFERENCE_REQUEST without queuing
            if (req_valid && (req_type == PKT_TYPE_INFERENCE)) begin
                if (any_busy) begin
                    err_valid_q <= 1'b1;
                    err_code_q  <= ERR_BUSY;
                    err_seq_q   <= req_seq;
                end else if (!frame_valid) begin
                    err_valid_q <= 1'b1;
                    err_code_q  <= ERR_NO_VALID_IMAGE;
                    err_seq_q   <= req_seq;
                end else begin
                    active_seq_q       <= req_seq;
                    infer_accepted_q   <= 1'b1;
                    load_idx_q         <= '0;
                    rd_inflight_q      <= 1'b0;
                    rd_inflight_addr_q <= '0;
                    state_q            <= GATE_PRELOAD;
                end
            end

            case (state_q)
                GATE_IDLE: begin
                    rd_inflight_q <= 1'b0;
                end

                GATE_PRELOAD: begin
                    // Consume synchronous read from cnn_input_buffer when valid
                    if (buf_rd_valid) begin
                        if (^buf_rd_data === 1'bx) begin
                            bank_a_wr_en_q   <= 1'b1;
                            bank_a_wr_addr_q <= rd_inflight_addr_q;
                            bank_a_wr_data_q <= 16'sd0;
                        end else begin
                            bank_a_wr_en_q   <= 1'b1;
                            bank_a_wr_addr_q <= rd_inflight_addr_q;
                            bank_a_wr_data_q <= $signed({8'd0, buf_rd_data});
                        end
                        rd_inflight_q <= 1'b0;

                        if (load_idx_q == (ADDR_WIDTH + 1)'(IMAGE_BYTES)) begin
                            state_q <= GATE_STARTING;
                        end
                    end

                    // Issue next read only when no read is in-flight and Bank A can accept
                    if (!rd_inflight_q && !buf_rd_valid && !bank_a_wr_en_q &&
                        input_load_ready && (load_idx_q < (ADDR_WIDTH + 1)'(IMAGE_BYTES))) begin
                        buf_rd_req_q       <= 1'b1;
                        buf_rd_addr_q      <= ADDR_WIDTH'(load_idx_q);
                        rd_inflight_addr_q <= ADDR_WIDTH'(load_idx_q);
                        rd_inflight_q      <= 1'b1;
                        load_idx_q         <= load_idx_q + 1'b1;
                    end else if (!rd_inflight_q && !buf_rd_valid && !bank_a_wr_en_q &&
                                 (load_idx_q == (ADDR_WIDTH + 1)'(IMAGE_BYTES))) begin
                        state_q <= GATE_STARTING;
                    end
                end

                GATE_STARTING: begin
                    if (!cnn_busy && !start_fired_q && !bank_a_wr_en_q) begin
                        cnn_start_q   <= 1'b1;
                        start_fired_q <= 1'b1;
                        state_q       <= GATE_RUNNING;
                    end
                end

                GATE_RUNNING: begin
                    if (cnn_done) begin
                        start_fired_q <= 1'b0;
                        state_q       <= GATE_IDLE;
                    end
                end

                default: state_q <= GATE_IDLE;
            endcase
        end
    end

endmodule
