`timescale 1ns/1ps
import cnn_packet_pkg::*;

module cnn_packet_rx #(
    // Max idle clocks between bytes inside a frame before ERR_INCOMPLETE_PACKET.
    parameter int unsigned TIMEOUT_CLKS = 1 << 20
) (
    input  logic        clk,
    input  logic        rst,

    // Byte stream from uart_rx / FIFO
    input  logic [7:0]  rx_data,
    input  logic        rx_valid,
    output logic        rx_ready,

    // Validated packet metadata (asserted only after CRC passes)
    output logic        packet_valid,
    input  logic        packet_ready,
    output logic [7:0]  packet_type,
    output logic [7:0]  packet_sequence,
    output logic [15:0] payload_length,

    // Streaming payload interface (gated by downstream ready)
    output logic [7:0]  payload_data,
    output logic        payload_valid,
    input  logic        payload_ready,
    output logic [15:0] payload_index,

    // Error / status reporting (single-cycle strobe; echoes offending sequence & type)
    output logic        packet_error,
    output logic [7:0]  error_code,
    output logic [7:0]  error_sequence,
    output logic [7:0]  error_pkt_type
);

    pkt_rx_state_t state_q;

    logic [7:0]  type_q;
    logic [7:0]  seq_q;
    logic [15:0] len_q;
    logic [15:0] pay_cnt_q;
    logic [15:0] crc_rx_q;

    logic        crc_init;
    logic        crc_data_valid;
    logic [7:0]  crc_data_in;
    logic [15:0] crc_out;

    logic        err_q;
    logic [7:0]  err_code_q;
    logic [7:0]  err_seq_q;
    logic [7:0]  err_type_q;

    logic        pkt_done_q;
    logic        hdr_type_ok;
    logic        hdr_length_ok;
    logic [15:0] len_next;

    crc16_ccitt #(
        .POLY     (CRC16_POLY),
        .INIT_VAL (CRC16_INIT),
        .XOR_OUT  (CRC16_XOR_OUT)
    ) u_crc16 (
        .clk        (clk),
        .rst        (rst),
        .init       (crc_init),
        .data_valid (crc_data_valid),
        .data_in    (crc_data_in),
        .crc_out    (crc_out)
    );

    int unsigned idle_cnt_q;
    logic        timeout_hit;

    // No timeout while idle or while a complete packet waits for packet_ready.
    assign timeout_hit = (state_q != PKT_RX_IDLE) && (state_q != PKT_RX_VALIDATE) &&
                         !rx_valid && (idle_cnt_q >= TIMEOUT_CLKS - 1);

    assign len_next = {rx_data, len_q[7:0]};

    always_comb begin
        hdr_type_ok = (type_q == PKT_TYPE_IMAGE) ||
                      (type_q == PKT_TYPE_INFERENCE) ||
                      (type_q == PKT_TYPE_STATUS);

        if (type_q == PKT_TYPE_IMAGE)
            hdr_length_ok = (len_next == 16'(MAX_IMAGE_PAYLOAD_BYTES));
        else if (type_q == PKT_TYPE_INFERENCE)
            hdr_length_ok = (len_next == 16'd0);
        else
            hdr_length_ok = (len_next <= 16'(MAX_PACKET_PAYLOAD_BYTES));
    end

    always_comb begin
        rx_ready       = 1'b0;
        payload_valid  = 1'b0;
        payload_data   = rx_data;
        payload_index  = pay_cnt_q;
        crc_init       = 1'b0;
        crc_data_valid = 1'b0;
        crc_data_in    = rx_data;

        case (state_q)
            PKT_RX_IDLE: begin
                rx_ready = 1'b1;
            end

            PKT_RX_SYNC_1: begin
                rx_ready = 1'b1;
                if (rx_valid && (rx_data == SYNC_BYTE_1))
                    crc_init = 1'b1;
            end

            PKT_RX_TYPE,
            PKT_RX_SEQ,
            PKT_RX_LEN_LO,
            PKT_RX_LEN_HI: begin
                rx_ready       = 1'b1;
                crc_data_valid = rx_valid;
                crc_data_in    = rx_data;
            end

            PKT_RX_PAYLOAD: begin
                if (pay_cnt_q < len_q) begin
                    payload_valid  = rx_valid;
                    payload_data   = rx_data;
                    rx_ready       = payload_ready;
                    crc_data_valid = rx_valid && payload_ready;
                    crc_data_in    = rx_data;
                end else begin
                    rx_ready = 1'b1;
                end
            end

            PKT_RX_CRC_LO,
            PKT_RX_CRC_HI: begin
                rx_ready = 1'b1;
            end

            PKT_RX_VALIDATE: begin
                rx_ready = 1'b0;
            end

            default: begin
                rx_ready = 1'b1;
            end
        endcase
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state_q    <= PKT_RX_IDLE;
            type_q     <= 8'h00;
            seq_q      <= 8'h00;
            len_q      <= 16'd0;
            pay_cnt_q  <= 16'd0;
            crc_rx_q   <= 16'h0000;
            err_q      <= 1'b0;
            err_code_q <= 8'h00;
            err_seq_q  <= 8'h00;
            err_type_q <= 8'h00;
            pkt_done_q <= 1'b0;
            idle_cnt_q <= 0;
        end else begin
            err_q <= 1'b0;

            if (rx_valid || (state_q == PKT_RX_IDLE) || (state_q == PKT_RX_VALIDATE))
                idle_cnt_q <= 0;
            else
                idle_cnt_q <= idle_cnt_q + 1;

            case (state_q)
                PKT_RX_IDLE: begin
                    pkt_done_q <= 1'b0;
                    if (rx_valid && rx_ready) begin
                        if (rx_data == SYNC_BYTE_0) begin
                            state_q <= PKT_RX_SYNC_1;
                        end
                    end
                end

                PKT_RX_SYNC_1: begin
                    if (rx_valid && rx_ready) begin
                        if (rx_data == SYNC_BYTE_1) begin
                            pay_cnt_q <= 16'd0;
                            state_q   <= PKT_RX_TYPE;
                        end else if (rx_data == SYNC_BYTE_0) begin
                            state_q   <= PKT_RX_SYNC_1;
                        end else begin
                            err_q      <= 1'b1;
                            err_code_q <= ERR_INVALID_SYNC;
                            err_seq_q  <= 8'h00;
                            err_type_q <= 8'h00;
                            state_q    <= PKT_RX_IDLE;
                        end
                    end
                end

                PKT_RX_TYPE: begin
                    if (rx_valid && rx_ready) begin
                        type_q  <= rx_data;
                        state_q <= PKT_RX_SEQ;
                    end
                end

                PKT_RX_SEQ: begin
                    if (rx_valid && rx_ready) begin
                        seq_q   <= rx_data;
                        state_q <= PKT_RX_LEN_LO;
                    end
                end

                PKT_RX_LEN_LO: begin
                    if (rx_valid && rx_ready) begin
                        len_q[7:0] <= rx_data;
                        state_q    <= PKT_RX_LEN_HI;
                    end
                end

                PKT_RX_LEN_HI: begin
                    if (rx_valid && rx_ready) begin
                        len_q     <= len_next;
                        pay_cnt_q <= 16'd0;

                        if (!hdr_type_ok) begin
                            err_q      <= 1'b1;
                            err_code_q <= ERR_UNSUPPORTED_TYPE;
                            err_seq_q  <= seq_q;
                            err_type_q <= type_q;
                            state_q    <= PKT_RX_IDLE;
                        end else if (!hdr_length_ok) begin
                            err_q      <= 1'b1;
                            err_code_q <= ERR_INVALID_LENGTH;
                            err_seq_q  <= seq_q;
                            err_type_q <= type_q;
                            state_q    <= PKT_RX_IDLE;
                        end else if (len_next == 16'd0) begin
                            state_q    <= PKT_RX_CRC_LO;
                        end else begin
                            state_q    <= PKT_RX_PAYLOAD;
                        end
                    end
                end

                PKT_RX_PAYLOAD: begin
                    if (rx_valid && payload_ready) begin
                        if ((pay_cnt_q + 16'd1) >= len_q) begin
                            pay_cnt_q <= pay_cnt_q + 16'd1;
                            state_q   <= PKT_RX_CRC_LO;
                        end else begin
                            pay_cnt_q <= pay_cnt_q + 16'd1;
                        end
                    end
                end

                PKT_RX_CRC_LO: begin
                    if (rx_valid && rx_ready) begin
                        crc_rx_q[7:0] <= rx_data;
                        state_q       <= PKT_RX_CRC_HI;
                    end
                end

                PKT_RX_CRC_HI: begin
                    if (rx_valid && rx_ready) begin
                        crc_rx_q[15:8] <= rx_data;
                        if ({rx_data, crc_rx_q[7:0]} == crc_out) begin
                            pkt_done_q <= 1'b1;
                            state_q    <= PKT_RX_VALIDATE;
                        end else begin
                            $display("[DBG_RX_CRC] seq=0x%02h type=0x%02h len=%0d pay_cnt=%0d rx_crc=0x%04h calc_crc=0x%04h",
                                     seq_q, type_q, len_q, pay_cnt_q, {rx_data, crc_rx_q[7:0]}, crc_out);
                            pkt_done_q <= 1'b0;
                            err_q      <= 1'b1;
                            err_code_q <= ERR_CRC_MISMATCH;
                            err_seq_q  <= seq_q;
                            err_type_q <= type_q;
                            state_q    <= PKT_RX_IDLE;
                        end
                    end
                end

                PKT_RX_VALIDATE: begin
                    if (pkt_done_q && packet_ready) begin
                        pkt_done_q <= 1'b0;
                        state_q    <= PKT_RX_IDLE;
                    end
                end

                default: begin
                    pkt_done_q <= 1'b0;
                    state_q    <= PKT_RX_IDLE;
                end
            endcase

            // Placed after the case so the abort wins.
            if (timeout_hit) begin
                err_q      <= 1'b1;
                err_code_q <= ERR_INCOMPLETE_PACKET;
                err_seq_q  <= (state_q inside {PKT_RX_SYNC_1, PKT_RX_TYPE, PKT_RX_SEQ}) ? 8'h00 : seq_q;
                err_type_q <= (state_q inside {PKT_RX_SYNC_1, PKT_RX_TYPE}) ? 8'h00 : type_q;
                pkt_done_q <= 1'b0;
                state_q    <= PKT_RX_IDLE;
            end
        end
    end

    assign packet_valid    = pkt_done_q && (state_q == PKT_RX_VALIDATE);
    assign packet_type     = type_q;
    assign packet_sequence = seq_q;
    assign payload_length  = len_q;
    assign packet_error    = err_q;
    assign error_code      = err_code_q;
    assign error_sequence  = err_seq_q;
    assign error_pkt_type  = err_type_q;

endmodule
