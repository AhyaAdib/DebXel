`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module cnn_result_controller #(
    parameter int NUM_CLASSES   = NUM_RESULT_CLASSES,    // 4
    parameter int PAYLOAD_BYTES = RESULT_PAYLOAD_BYTES   // 21
)(
    input  logic                                   clk,
    input  logic                                   rst,

    // Completion snapshot from CNN / gate / timer
    input  logic                                   result_valid,
    input  logic [7:0]                             pred_class,
    input  logic signed [NUM_CLASSES-1:0][31:0]    scores,
    input  logic [31:0]                            cycle_count,
    input  logic [7:0]                             req_seq,

    // Packet TX streaming interface (compatible with cnn_packet_tx)
    output logic                                   tx_hdr_valid,
    input  logic                                   tx_hdr_ready,
    output logic [7:0]                             tx_type,
    output logic [7:0]                             tx_seq,
    output logic [15:0]                            tx_len,
    output logic                                   tx_payload_valid,
    output logic [7:0]                             tx_payload_data,
    input  logic                                   tx_payload_ready,
    input  logic                                   tx_done,

    // Status
    output logic                                   busy,
    output logic                                   dup_suppressed
);

    typedef enum logic [1:0] {
        RC_IDLE    = 2'd0,
        RC_TX_HDR  = 2'd1,
        RC_TX_DATA = 2'd2,
        RC_WAIT_TX = 2'd3
    } rc_state_t;

    rc_state_t            state_q;
    logic [7:0]           payload_q [0:PAYLOAD_BYTES-1];
    logic [7:0]           seq_q;
    logic [4:0]           byte_idx_q;
    logic                 sent_for_valid_q;
    logic                 dup_suppressed_q;

    // Pack 21-byte Little Endian payload:
    //   [0]      : UINT8 predicted class ID
    //   [1..4]   : INT32 LE score[0] (cat)
    //   [5..8]   : INT32 LE score[1] (dog)
    //   [9..12]  : INT32 LE score[2] (deer)
    //   [13..16] : INT32 LE score[3] (horse)
    //   [17..20] : UINT32 LE cycle_count
    always_ff @(posedge clk) begin
        if (rst) begin
            state_q          <= RC_IDLE;
            seq_q            <= 8'h00;
            byte_idx_q       <= 5'd0;
            sent_for_valid_q <= 1'b0;
            dup_suppressed_q <= 1'b0;
            for (int i = 0; i < PAYLOAD_BYTES; i++) begin
                payload_q[i] <= 8'h00;
            end
        end else begin
            dup_suppressed_q <= 1'b0;

            // Rearm duplicate suppression once result_valid drops
            if (!result_valid && (state_q == RC_IDLE)) begin
                sent_for_valid_q <= 1'b0;
            end

            case (state_q)
                RC_IDLE: begin
                    if (result_valid) begin
                        if (sent_for_valid_q) begin
                            dup_suppressed_q <= 1'b1;
                        end else begin
                            seq_q <= req_seq;

                            payload_q[0] <= pred_class;
                            for (int c = 0; c < NUM_CLASSES; c++) begin
                                payload_q[1 + c*4 + 0] <= scores[c][7:0];
                                payload_q[1 + c*4 + 1] <= scores[c][15:8];
                                payload_q[1 + c*4 + 2] <= scores[c][23:16];
                                payload_q[1 + c*4 + 3] <= scores[c][31:24];
                            end
                            payload_q[17] <= cycle_count[7:0];
                            payload_q[18] <= cycle_count[15:8];
                            payload_q[19] <= cycle_count[23:16];
                            payload_q[20] <= cycle_count[31:24];

                            byte_idx_q       <= 5'd0;
                            sent_for_valid_q <= 1'b1;
                            state_q          <= RC_TX_HDR;
                        end
                    end
                end

                RC_TX_HDR: begin
                    if (result_valid) begin
                        dup_suppressed_q <= 1'b1;
                    end
                    if (tx_hdr_ready) begin
                        state_q <= RC_TX_DATA;
                    end
                end

                RC_TX_DATA: begin
                    if (result_valid) begin
                        dup_suppressed_q <= 1'b1;
                    end
                    if (tx_payload_ready) begin
                        if (byte_idx_q == 5'(PAYLOAD_BYTES - 1)) begin
                            byte_idx_q <= 5'd0;
                            state_q    <= RC_WAIT_TX;
                        end else begin
                            byte_idx_q <= byte_idx_q + 5'd1;
                        end
                    end
                end

                RC_WAIT_TX: begin
                    if (result_valid) begin
                        dup_suppressed_q <= 1'b1;
                    end
                    if (tx_done) begin
                        state_q <= RC_IDLE;
                    end
                end

                default: state_q <= RC_IDLE;
            endcase
        end
    end

    assign tx_hdr_valid     = (state_q == RC_TX_HDR);
    assign tx_type          = PKT_TYPE_RESULT;
    assign tx_seq           = seq_q;
    assign tx_len           = 16'(PAYLOAD_BYTES);
    assign tx_payload_valid = (state_q == RC_TX_DATA);
    assign tx_payload_data  = payload_q[byte_idx_q];
    assign busy             = (state_q != RC_IDLE);
    assign dup_suppressed   = dup_suppressed_q;

endmodule
