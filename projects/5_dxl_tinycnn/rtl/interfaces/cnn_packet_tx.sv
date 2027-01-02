
`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module cnn_packet_tx (
    input  logic        clk,
    input  logic        rst,

    // Packet request interface (accepted only when tx_idle && !busy)
    input  logic        pkt_start,
    input  logic [7:0]  pkt_type,
    input  logic [7:0]  pkt_sequence,
    input  logic [15:0] pkt_length,
    output logic        pkt_ready,

    // Streaming payload pull interface (used when pkt_length > 0)
    input  logic [7:0]  payload_data,
    input  logic        payload_valid,
    output logic        payload_ready,
    output logic [15:0] payload_index,

    // Byte stream toward sync_fifo / uart_tx
    output logic [7:0]  tx_data,
    output logic        tx_valid,
    input  logic        tx_ready,

    // Status strobes
    output logic        tx_busy,
    output logic        tx_done
);

    typedef enum logic [2:0] {
        PKT_TX_IDLE      = 3'd0,
        PKT_TX_SYNC_0    = 3'd1,
        PKT_TX_SYNC_1    = 3'd2,
        PKT_TX_TYPE      = 3'd3,
        PKT_TX_SEQ       = 3'd4,
        PKT_TX_LEN_LO    = 3'd5,
        PKT_TX_LEN_HI    = 3'd6,
        PKT_TX_PAYLOAD   = 3'd7
    } tx_hdr_state_t;

    typedef enum logic [1:0] {
        TX_PHASE_FRAME   = 2'd0,
        TX_PHASE_CRC_LO  = 2'd1,
        TX_PHASE_CRC_HI  = 2'd2,
        TX_PHASE_DONE    = 2'd3
    } tx_phase_t;

    tx_hdr_state_t state_q;
    tx_phase_t     phase_q;

    logic [7:0]  type_q;
    logic [7:0]  seq_q;
    logic [15:0] len_q;
    logic [15:0] pay_cnt_q;

    logic        crc_init;
    logic        crc_data_valid;
    logic [7:0]  crc_data_in;
    logic [15:0] crc_out;

    logic        tx_done_q;
    logic        fire;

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

    assign pkt_ready     = (state_q == PKT_TX_IDLE) && (phase_q == TX_PHASE_FRAME) && !tx_done_q;
    assign tx_busy       = (state_q != PKT_TX_IDLE) || (phase_q != TX_PHASE_FRAME);
    assign tx_done       = tx_done_q;
    assign payload_index = pay_cnt_q;

    always_comb begin
        tx_valid       = 1'b0;
        tx_data        = 8'h00;
        payload_ready  = 1'b0;
        crc_init       = 1'b0;
        crc_data_valid = 1'b0;
        crc_data_in    = 8'h00;

        if (phase_q == TX_PHASE_CRC_LO) begin
            tx_valid = 1'b1;
            tx_data  = crc_out[7:0];
        end else if (phase_q == TX_PHASE_CRC_HI) begin
            tx_valid = 1'b1;
            tx_data  = crc_out[15:8];
        end else if (phase_q == TX_PHASE_FRAME) begin
            case (state_q)
                PKT_TX_IDLE: begin
                    tx_valid = 1'b0;
                end
                PKT_TX_SYNC_0: begin
                    tx_valid = 1'b1;
                    tx_data  = SYNC_BYTE_0;
                    crc_init = tx_ready;
                end
                PKT_TX_SYNC_1: begin
                    tx_valid = 1'b1;
                    tx_data  = SYNC_BYTE_1;
                end
                PKT_TX_TYPE: begin
                    tx_valid       = 1'b1;
                    tx_data        = type_q;
                    crc_data_valid = tx_ready;
                    crc_data_in    = type_q;
                end
                PKT_TX_SEQ: begin
                    tx_valid       = 1'b1;
                    tx_data        = seq_q;
                    crc_data_valid = tx_ready;
                    crc_data_in    = seq_q;
                end
                PKT_TX_LEN_LO: begin
                    tx_valid       = 1'b1;
                    tx_data        = len_q[7:0];
                    crc_data_valid = tx_ready;
                    crc_data_in    = len_q[7:0];
                end
                PKT_TX_LEN_HI: begin
                    tx_valid       = 1'b1;
                    tx_data        = len_q[15:8];
                    crc_data_valid = tx_ready;
                    crc_data_in    = len_q[15:8];
                end
                PKT_TX_PAYLOAD: begin
                    tx_valid       = payload_valid;
                    tx_data        = payload_data;
                    payload_ready  = tx_ready;
                    crc_data_valid = payload_valid && tx_ready;
                    crc_data_in    = payload_data;
                end
                default: begin
                    tx_valid = 1'b0;
                end
            endcase
        end
    end

    assign fire = tx_valid && tx_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            state_q       <= PKT_TX_IDLE;
            phase_q       <= TX_PHASE_FRAME;
            type_q        <= 8'h00;
            seq_q         <= 8'h00;
            len_q         <= 16'd0;
            pay_cnt_q     <= 16'd0;
            tx_done_q     <= 1'b0;
        end else begin
            tx_done_q <= 1'b0;

            case (phase_q)
                TX_PHASE_FRAME: begin
                    case (state_q)
                        PKT_TX_IDLE: begin
                            if (pkt_start && pkt_ready) begin
                                type_q    <= pkt_type;
                                seq_q     <= pkt_sequence;
                                len_q     <= pkt_length;
                                pay_cnt_q <= 16'd0;
                                state_q   <= PKT_TX_SYNC_0;
                            end
                        end

                        PKT_TX_SYNC_0: if (fire) state_q <= PKT_TX_SYNC_1;
                        PKT_TX_SYNC_1: if (fire) state_q <= PKT_TX_TYPE;
                        PKT_TX_TYPE:   if (fire) state_q <= PKT_TX_SEQ;
                        PKT_TX_SEQ:    if (fire) state_q <= PKT_TX_LEN_LO;
                        PKT_TX_LEN_LO: if (fire) state_q <= PKT_TX_LEN_HI;

                        PKT_TX_LEN_HI: begin
                            if (fire) begin
                                if (len_q == 16'd0) begin
                                    phase_q       <= TX_PHASE_CRC_LO;
                                end else begin
                                    state_q <= PKT_TX_PAYLOAD;
                                end
                            end
                        end

                        PKT_TX_PAYLOAD: begin
                            if (fire) begin
                                if ((pay_cnt_q + 16'd1) >= len_q) begin
                                    pay_cnt_q     <= pay_cnt_q + 16'd1;
                                    phase_q       <= TX_PHASE_CRC_LO;
                                end else begin
                                    pay_cnt_q <= pay_cnt_q + 16'd1;
                                end
                            end
                        end

                        default: state_q <= PKT_TX_IDLE;
                    endcase
                end

                TX_PHASE_CRC_LO: begin
                    if (fire)
                        phase_q <= TX_PHASE_CRC_HI;
                end

                TX_PHASE_CRC_HI: begin
                    if (fire) begin
                        tx_done_q <= 1'b1;
                        state_q   <= PKT_TX_IDLE;
                        phase_q   <= TX_PHASE_FRAME;
                    end
                end

                default: begin
                    state_q <= PKT_TX_IDLE;
                    phase_q <= TX_PHASE_FRAME;
                end
            endcase
        end
    end

endmodule
