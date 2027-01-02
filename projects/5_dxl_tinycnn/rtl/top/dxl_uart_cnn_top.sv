`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"
import dxl_tinycnn_config_pkg::*;

module dxl_uart_cnn_top #(
    parameter int unsigned CLK_HZ           = `CLOCK_HZ,
    parameter int unsigned UART_BAUD        = `UART_BAUD,
    parameter int unsigned CLKS_PER_BIT     = (UART_BAUD > 0) ? (CLK_HZ / UART_BAUD) : 104,
    parameter int unsigned IMAGE_BYTES      = MAX_IMAGE_PAYLOAD_BYTES, // 3072
    parameter int unsigned ADDR_WIDTH       = (IMAGE_BYTES > 1) ? $clog2(IMAGE_BYTES) : 1,
    parameter int unsigned NUM_CLASSES      = NUM_RESULT_CLASSES,    // 4
    parameter int unsigned RESULT_BYTES     = RESULT_PAYLOAD_BYTES,  // 21
    parameter int unsigned ERROR_BYTES      = ERROR_PAYLOAD_BYTES,   // 4
    parameter int unsigned TX_FIFO_DEPTH    = 256,
    parameter int unsigned RX_TIMEOUT_BITS  = 320, // inter-byte idle limit
    parameter string       WEIGHT_INIT_FILE = "rtl/memory/param/cnn_weights.hex",
    parameter string       BIAS_INIT_FILE   = "rtl/memory/param/cnn_biases.hex"
)(
    input  logic       clk,
    input  logic       rst,

    input  logic       uart_rx,
    output logic       uart_tx,

    // Frozen 4-LED Cmod S7-25 status bus (E2, K1, J1, E1)
    output logic [3:0] led
);

    localparam int unsigned LAYER_IDX_BITS =
        (CNN_LAYER_COUNT > 1) ? $clog2(CNN_LAYER_COUNT) : 1;
    localparam int unsigned CLASS_IDX_BITS =
        (NUM_CLASSES > 1) ? $clog2(NUM_CLASSES) : 1;
    localparam int unsigned FEAT_ADDR_BITS = 16;

    // -------------------------------------------------------------------------
    // 1. UART RX & Packet Framing (CRC-16/CCITT-FALSE)
    // -------------------------------------------------------------------------
    logic [7:0]  rx_byte;
    logic        rx_byte_valid;
    logic        rx_byte_ready;

    logic        rx_packet_valid;
    logic        rx_packet_ready;
    logic [7:0]  rx_packet_type;
    logic [7:0]  rx_packet_sequence;
    logic [15:0] rx_payload_length;

    logic [7:0]  rx_payload_data;
    logic        rx_payload_valid;
    logic        rx_payload_ready;
    logic [15:0] rx_payload_index;
    logic        ic_payload_ready;
    logic        frame_drop;      // current frame started while busy: drain and discard
    logic        busy_drop_pulse; // one ERR_BUSY per discarded request

    logic        rx_packet_error;
    logic [7:0]  rx_error_code;
    logic [7:0]  rx_error_sequence;
    logic [7:0]  rx_error_pkt_type;

    uart_rx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) u_uart_rx (
        .clk       (clk),
        .rst       (rst),
        .rx_serial (uart_rx),
        .rx_data   (rx_byte),
        .rx_valid  (rx_byte_valid)
    );

    cnn_packet_rx #(
        .TIMEOUT_CLKS (CLKS_PER_BIT * RX_TIMEOUT_BITS)
    ) u_packet_rx (
        .clk             (clk),
        .rst             (rst),
        .rx_data         (rx_byte),
        .rx_valid        (rx_byte_valid),
        .rx_ready        (rx_byte_ready),
        .packet_valid    (rx_packet_valid),
        .packet_ready    (rx_packet_ready),
        .packet_type     (rx_packet_type),
        .packet_sequence (rx_packet_sequence),
        .payload_length  (rx_payload_length),
        .payload_data    (rx_payload_data),
        .payload_valid   (rx_payload_valid),
        .payload_ready   (rx_payload_ready),
        .payload_index   (rx_payload_index),
        .packet_error    (rx_packet_error),
        .error_code      (rx_error_code),
        .error_sequence  (rx_error_sequence),
        .error_pkt_type  (rx_error_pkt_type)
    );

    // Streaming RX state tap so cnn_input_controller enters CTRL_RECEIVING
    // as soon as LEN_HI completes (before post-CRC PKT_RX_VALIDATE).
    wire [3:0] rx_state_tap = u_packet_rx.state_q;
    logic      rx_hdr_active;
    logic      rx_pkt_accepted;
    logic      rx_pkt_crc_ok_pulse;

    always_comb begin
        rx_hdr_active = (rx_state_tap == 4'd6) || // PKT_RX_PAYLOAD
                        (rx_state_tap == 4'd7) || // PKT_RX_CRC_LO
                        (rx_state_tap == 4'd8) || // PKT_RX_CRC_HI
                        (rx_state_tap == 4'd9);   // PKT_RX_VALIDATE
    end

    assign rx_pkt_accepted     = rx_packet_valid && rx_packet_ready;
    assign rx_pkt_crc_ok_pulse = rx_pkt_accepted && !rx_packet_error;

    // -------------------------------------------------------------------------
    // 2. WP08-B: 3,072-Byte Staging Buffer & Input Controller
    // -------------------------------------------------------------------------
    logic                  buf_wr_en;
    logic [ADDR_WIDTH-1:0] buf_wr_addr;
    logic [7:0]            buf_wr_data;
    logic                  buf_wr_ack;
    logic                  buf_wr_err;
    logic                  buf_commit_frame;
    logic                  buf_invalidate_frame;
    logic                  buf_busy_lock;
    logic                  buf_frame_valid;
    logic [ADDR_WIDTH:0]   buf_byte_count;

    logic                  gate_buf_rd_req;
    logic [ADDR_WIDTH-1:0] gate_buf_rd_addr;
    logic                  buf_rd_valid;
    logic [7:0]            buf_rd_data;
    logic                  buf_rd_err;
    logic                  buf_busy_locked;

    logic                  scaled_valid;
    logic signed [15:0]    scaled_data;
    logic [ADDR_WIDTH-1:0] scaled_addr;

    logic                  frame_ready_raw;
    logic                  frame_ready;
    logic [7:0]            last_img_seq;
    logic                  ic_err_valid;
    logic [7:0]            ic_err_code;
    logic [7:0]            ic_err_seq;

    logic                  preload_active;
    logic                  cnn_busy;
    logic                  cnn_done;

    cnn_input_buffer #(
        .DEPTH      (IMAGE_BYTES),
        .DATA_WIDTH (8),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) u_input_buffer (
        .clk              (clk),
        .rst              (rst),
        .wr_en            (buf_wr_en),
        .wr_addr          (buf_wr_addr),
        .wr_data          (buf_wr_data),
        .wr_ack           (buf_wr_ack),
        .wr_err           (buf_wr_err),
        .commit_frame     (buf_commit_frame),
        .invalidate_frame (buf_invalidate_frame),
        .busy_lock        (buf_busy_lock),
        .rd_en            (gate_buf_rd_req),
        .rd_addr          (gate_buf_rd_addr),
        .rd_data          (buf_rd_data),
        .rd_valid         (buf_rd_valid),
        .rd_err           (buf_rd_err),
        .frame_valid      (buf_frame_valid),
        .byte_count       (buf_byte_count),
        .busy_locked      (buf_busy_locked)
    );

    cnn_input_controller #(
        .IMAGE_BYTES (IMAGE_BYTES),
        .ADDR_WIDTH  (ADDR_WIDTH)
    ) u_input_controller (
        .clk                  (clk),
        .rst                  (rst),
        .pkt_hdr_valid        (rx_hdr_active && !frame_drop),
        .pkt_type             (rx_packet_type),
        .pkt_seq              (rx_packet_sequence),
        .pkt_len              (rx_payload_length),
        .pkt_payload_valid    (rx_payload_valid && !frame_drop),
        .pkt_payload_data     (rx_payload_data),
        .pkt_payload_ready    (ic_payload_ready),
        .pkt_done             (rx_pkt_accepted && !frame_drop),
        .pkt_crc_ok           (rx_pkt_crc_ok_pulse && !frame_drop),
        .pkt_err_valid        (rx_packet_error && !frame_drop),
        .pkt_err_code         (rx_error_code),
        .cnn_busy             (cnn_busy),
        .preload_active       (preload_active),
        .buf_wr_en            (buf_wr_en),
        .buf_wr_addr          (buf_wr_addr),
        .buf_wr_data          (buf_wr_data),
        .buf_wr_ack           (buf_wr_ack),
        .buf_wr_err           (buf_wr_err),
        .buf_commit_frame     (buf_commit_frame),
        .buf_invalidate_frame (buf_invalidate_frame),
        .buf_busy_lock        (buf_busy_lock),
        .buf_frame_valid      (buf_frame_valid),
        .buf_byte_count       (buf_byte_count),
        .scaled_valid         (scaled_valid),
        .scaled_data          (scaled_data),
        .scaled_addr          (scaled_addr),
        .frame_ready          (frame_ready_raw),
        .last_seq             (last_img_seq),
        .err_valid            (ic_err_valid),
        .err_code             (ic_err_code),
        .err_seq              (ic_err_seq)
    );

    // -------------------------------------------------------------------------
    // 3. WP08-C: Bank A Preload & Single-Shot Inference Gate
    // -------------------------------------------------------------------------
    logic                  input_load_ready;
    logic                  bank_a_wr_en;
    logic [ADDR_WIDTH-1:0] bank_a_wr_addr;
    logic signed [15:0]    bank_a_wr_data;
    logic                  cnn_start;
    logic                  gate_busy;
    logic                  infer_accepted;
    logic [7:0]            active_seq;
    logic                  gate_err_valid;
    logic [7:0]            gate_err_code;
    logic [7:0]            gate_err_seq;

    logic                  infer_active_q;
    logic [7:0]            latched_infer_seq_q;

    // A frame arriving during preload/inference is consumed here and never shown
    // to the input controller or gate. Otherwise payload_ready stays low, the
    // parser stalls (UART has no backpressure) and ERR_BUSY repeats forever.
    // The decision is taken on the first cycle and held for the whole frame.
    logic frame_seen_q;
    logic frame_drop_q;
    logic system_busy;

    assign system_busy = preload_active || cnn_busy || infer_active_q || gate_busy;
    // The frame_seen_q term also covers the packet_error cycle after a bad CRC.
    assign frame_drop  = frame_seen_q  ? frame_drop_q :
                         rx_hdr_active ? system_busy  : 1'b0;

    always_ff @(posedge clk) begin
        if (rst) begin
            frame_seen_q <= 1'b0;
            frame_drop_q <= 1'b0;
        end else begin
            frame_seen_q <= rx_hdr_active;
            frame_drop_q <= rx_hdr_active && frame_drop;
        end
    end

    assign rx_payload_ready = frame_drop || ic_payload_ready;
    assign busy_drop_pulse  = rx_pkt_accepted && frame_drop &&
                              ((rx_packet_type == PKT_TYPE_IMAGE) ||
                               (rx_packet_type == PKT_TYPE_INFERENCE));

    assign frame_ready = frame_ready_raw && buf_frame_valid &&
                         !preload_active && !cnn_busy && !infer_active_q;

    cnn_inference_gate #(
        .IMAGE_BYTES (IMAGE_BYTES),
        .ADDR_WIDTH  (ADDR_WIDTH)
    ) u_inference_gate (
        .clk              (clk),
        .rst              (rst),
        .req_valid        (rx_packet_valid && !frame_drop),
        .req_type         (rx_packet_type),
        .req_seq          (rx_packet_sequence),
        .frame_valid      (frame_ready),
        .buf_rd_en        (1'b0), // unused inside the gate
        .buf_rd_valid     (buf_rd_valid),
        .buf_rd_data      (buf_rd_data),
        .buf_rd_req       (gate_buf_rd_req),
        .buf_rd_addr      (gate_buf_rd_addr),
        .input_load_ready (input_load_ready),
        .cnn_busy         (cnn_busy),
        .cnn_done         (cnn_done),
        .preload_active   (preload_active),
        .bank_a_wr_en     (bank_a_wr_en),
        .bank_a_wr_addr   (bank_a_wr_addr),
        .bank_a_wr_data   (bank_a_wr_data),
        .cnn_start        (cnn_start),
        .gate_busy        (gate_busy),
        .infer_accepted   (infer_accepted),
        .active_seq       (active_seq),
        .err_valid        (gate_err_valid),
        .err_code         (gate_err_code),
        .err_seq          (gate_err_seq)
    );

    logic        arb_busy;
    logic        err_mode_q;

    assign rx_packet_ready = rx_packet_valid &&
        (frame_drop ||
         ((rx_packet_type == PKT_TYPE_IMAGE)
              ? (!preload_active && !cnn_busy && !infer_active_q)
              : ((rx_packet_type == PKT_TYPE_INFERENCE)
                     ? (!preload_active && !cnn_busy && !gate_busy && !infer_active_q)
                     : (!err_mode_q || !arb_busy))));

    // -------------------------------------------------------------------------
    // 4. WP07 Multilayer CNN Controller (untouched compute RTL)
    // -------------------------------------------------------------------------
    logic                                ctrl_sequence_done;
    logic                                ctrl_boundary_wait;
    logic                                ctrl_classifier_ready;
    logic                                ctrl_layer_error;
    logic                                ctrl_mem_error;
    logic                                ctrl_layer_overflow;
    logic [LAYER_IDX_BITS-1:0]           ctrl_active_layer_idx;
    logic signed [31:0]                  ctrl_class_scores [0:NUM_CLASSES-1];
    logic                                ctrl_scores_valid;
    logic [CLASS_IDX_BITS-1:0]           ctrl_predicted_class;
    logic                                ctrl_argmax_valid;
    logic                                ctrl_argmax_done;

    logic signed [NUM_CLASSES-1:0][31:0] packed_scores;
    logic                                result_latch_valid;
    logic                                cnn_done_latch_q;

    cnn_multilayer_controller #(
        .ACT_BITS            (`CNN_ACT_BITS),
        .ACC_BITS            (`CNN_ACC_BITS),
        .WEIGHT_BITS         (`CNN_WEIGHT_BITS),
        .FRAC_BITS           (`CNN_FRAC_BITS),
        .NUM_CLASSES         (NUM_CLASSES),
        .CLASSIFIER_FEATURES (1024),
        .CLASSIFIER_LAYER    (6),
        .LAYER_IDX_BITS      (LAYER_IDX_BITS),
        .FEATURE_ADDR_BITS   (FEAT_ADDR_BITS),
        .CLASS_IDX_BITS      (CLASS_IDX_BITS),
        .WEIGHT_INIT_FILE    (WEIGHT_INIT_FILE),
        .BIAS_INIT_FILE      (BIAS_INIT_FILE)
    ) u_cnn_controller (
        .clk              (clk),
        .rst              (rst),
        .start            (cnn_start),
        .start_layer_idx  ({LAYER_IDX_BITS{1'b0}}),
        .busy             (cnn_busy),
        .sequence_done    (ctrl_sequence_done),
        .boundary_wait    (ctrl_boundary_wait),
        .classifier_ready (ctrl_classifier_ready),
        .layer_error      (ctrl_layer_error),
        .mem_error        (ctrl_mem_error),
        .layer_overflow   (ctrl_layer_overflow),
        .active_layer_idx (ctrl_active_layer_idx),
        .class_scores     (ctrl_class_scores),
        .scores_valid     (ctrl_scores_valid),
        .predicted_class  (ctrl_predicted_class),
        .argmax_valid     (ctrl_argmax_valid),
        .argmax_done      (ctrl_argmax_done),
        .input_load_en    (preload_active && bank_a_wr_en),
        .input_load_addr  (FEAT_ADDR_BITS'(bank_a_wr_addr)),
        .input_load_data  (bank_a_wr_data),
        .input_load_ready (input_load_ready)
    );

    always_comb begin
        for (int c = 0; c < int'(NUM_CLASSES); c++) begin
            packed_scores[c] = ctrl_class_scores[c];
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            infer_active_q      <= 1'b0;
            latched_infer_seq_q <= 8'h00;
            cnn_done_latch_q    <= 1'b0;
        end else begin
            if (cnn_start) begin
                cnn_done_latch_q <= 1'b0;
            end else if (ctrl_argmax_done || ctrl_sequence_done) begin
                cnn_done_latch_q <= 1'b1;
            end

            if (infer_accepted) begin
                infer_active_q      <= 1'b1;
                latched_infer_seq_q <= active_seq;
            end else if (ctrl_argmax_done || ctrl_sequence_done ||
                         ctrl_layer_error || ctrl_mem_error || !cnn_busy) begin
                infer_active_q      <= 1'b0;
            end
        end
    end

    assign cnn_done           = ctrl_argmax_done || ctrl_sequence_done ||
                                (cnn_done_latch_q && !cnn_busy) ||
                                ctrl_layer_error || ctrl_mem_error; // release the gate on error
    assign result_latch_valid = ctrl_argmax_done && ctrl_scores_valid &&
                                !ctrl_layer_error && !ctrl_mem_error;

    // -------------------------------------------------------------------------
    // 5. WP08-D: CNN-Only Cycle Timer & 21B LE Result Controller
    // -------------------------------------------------------------------------
    logic        timer_running;
    logic        timer_frozen;
    logic        timer_saturated;
    logic [31:0] infer_cycles;

    logic        rc_tx_hdr_valid;
    logic        rc_tx_hdr_ready;
    logic [7:0]  rc_tx_type;
    logic [7:0]  rc_tx_seq;
    logic [15:0] rc_tx_len;
    logic        rc_tx_payload_valid;
    logic [7:0]  rc_tx_payload_data;
    logic        rc_tx_payload_ready;
    logic        rc_tx_done;
    logic        rc_busy;
    logic        rc_dup_suppressed;

    logic        uart_tx_busy;
    logic        tx_fifo_empty;

    cnn_inference_timer #(.CLK_HZ(CLK_HZ)) u_inference_timer (
        .clk         (clk),
        .rst         (rst),
        .cnn_start   (cnn_start),
        .cnn_busy    (cnn_busy),
        .cnn_done    (cnn_done),
        .tx_active   (rc_busy || arb_busy || uart_tx_busy || !tx_fifo_empty),
        .running     (timer_running),
        .frozen      (timer_frozen),
        .saturated   (timer_saturated),
        .cycle_count (infer_cycles)
    );

    cnn_result_controller #(
        .NUM_CLASSES   (NUM_CLASSES),
        .PAYLOAD_BYTES (RESULT_BYTES)
    ) u_result_controller (
        .clk              (clk),
        .rst              (rst),
        .result_valid     (result_latch_valid),
        .pred_class       ({{(8-CLASS_IDX_BITS){1'b0}}, ctrl_predicted_class}),
        .scores           (packed_scores),
        .cycle_count      (infer_cycles),
        .req_seq          (latched_infer_seq_q),
        .tx_hdr_valid     (rc_tx_hdr_valid),
        .tx_hdr_ready     (rc_tx_hdr_ready),
        .tx_type          (rc_tx_type),
        .tx_seq           (rc_tx_seq),
        .tx_len           (rc_tx_len),
        .tx_payload_valid (rc_tx_payload_valid),
        .tx_payload_data  (rc_tx_payload_data),
        .tx_payload_ready (rc_tx_payload_ready),
        .tx_done          (rc_tx_done),
        .busy             (rc_busy),
        .dup_suppressed   (rc_dup_suppressed)
    );

    // -------------------------------------------------------------------------
    // 6. Deterministic 21B Staging + Error Latch/Arbiter + Packet TX + FIFO
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        RES_IDLE    = 2'd0,
        RES_CAPTURE = 2'd1,
        RES_TX_WAIT = 2'd2
    } res_state_t;

    res_state_t  res_state_q;
    logic [7:0]  result_buf_q [0:RESULT_BYTES-1];
    logic [4:0]  rc_cap_idx_q;
    logic [7:0]  res_type_q;
    logic [7:0]  res_seq_q;
    logic [15:0] res_len_q;
    logic        res_start_pulse_q;
    logic        res_tx_launched_q;

    typedef enum logic [1:0] {
        ARB_IDLE     = 2'd0,
        ARB_ERR_REQ  = 2'd1,
        ARB_ERR_DATA = 2'd2,
        ARB_ERR_DONE = 2'd3
    } arb_state_t;

    arb_state_t  arb_state_q;
    logic [7:0]  err_payload_q [0:ERROR_BYTES-1];
    logic [7:0]  err_seq_q;

    logic        err_pending_q;
    logic [7:0]  err_pending_code_q;
    logic [7:0]  err_pending_seq_q;
    logic [7:0]  err_pending_type_q;

    logic        any_err_pulse;
    logic [7:0]  next_err_code;
    logic [7:0]  next_err_seq;
    logic [7:0]  next_err_type;

    // Edge-detect so a held err_valid queues one ERROR packet, not a flood.
    logic ic_err_valid_q;
    logic gate_err_valid_q;

    always_ff @(posedge clk) begin
        if (rst) begin
            ic_err_valid_q   <= 1'b0;
            gate_err_valid_q <= 1'b0;
        end else begin
            ic_err_valid_q   <= ic_err_valid;
            gate_err_valid_q <= gate_err_valid;
        end
    end

    always_comb begin
        any_err_pulse = 1'b0;
        next_err_code = 8'h00;
        next_err_seq  = rx_error_sequence;
        next_err_type = rx_error_pkt_type;

        if (rx_packet_error) begin
            any_err_pulse = 1'b1;
            next_err_code = rx_error_code;
            next_err_seq  = rx_error_sequence;
            next_err_type = rx_error_pkt_type;
        end else if (busy_drop_pulse) begin
            any_err_pulse = 1'b1;
            next_err_code = ERR_BUSY;
            next_err_seq  = rx_packet_sequence;
            next_err_type = rx_packet_type;
        end else if (ic_err_valid && !ic_err_valid_q) begin
            any_err_pulse = 1'b1;
            next_err_code = ic_err_code;
            next_err_seq  = ic_err_seq;
            next_err_type = PKT_TYPE_IMAGE;
        end else if (gate_err_valid && !gate_err_valid_q) begin
            any_err_pulse = 1'b1;
            next_err_code = gate_err_code;
            next_err_seq  = gate_err_seq;
            next_err_type = PKT_TYPE_INFERENCE;
        end else if (ctrl_mem_error || ctrl_layer_error) begin
            any_err_pulse = 1'b1;
            next_err_code = ERR_UART_TRANSPORT;
            next_err_seq  = latched_infer_seq_q;
            next_err_type = PKT_TYPE_RESULT;
        end
    end

    logic        ptx_start;
    logic [7:0]  ptx_type;
    logic [7:0]  ptx_sequence;
    logic [15:0] ptx_length;
    logic        ptx_ready;

    logic [7:0]  ptx_payload_data;
    logic        ptx_payload_valid;
    logic        ptx_payload_ready;
    logic [15:0] ptx_payload_index;

    logic [7:0]  ptx_tx_data;
    logic        ptx_tx_valid;
    logic        ptx_tx_ready;
    logic        ptx_tx_busy;
    logic        ptx_tx_done;

    logic        err_consumed_pulse;

    int          err_idx;
    int          res_idx;

    // Capture all 21 result bytes before starting packet TX
    always_ff @(posedge clk) begin
        if (rst) begin
            res_state_q       <= RES_IDLE;
            rc_cap_idx_q      <= 5'd0;
            res_type_q        <= PKT_TYPE_RESULT;
            res_seq_q         <= 8'h00;
            res_len_q         <= 16'(RESULT_BYTES);
            res_start_pulse_q <= 1'b0;
            res_tx_launched_q <= 1'b0;
            for (int i = 0; i < int'(RESULT_BYTES); i++) begin
                result_buf_q[i] <= 8'h00;
            end
        end else begin
            res_start_pulse_q <= 1'b0;
            case (res_state_q)
                RES_IDLE: begin
                    rc_cap_idx_q      <= 5'd0;
                    res_tx_launched_q <= 1'b0;
                    if (rc_tx_hdr_valid && !err_mode_q && !arb_busy) begin
                        res_type_q  <= rc_tx_type;
                        res_seq_q   <= rc_tx_seq;
                        res_len_q   <= rc_tx_len;
                        res_state_q <= RES_CAPTURE;
                    end
                end

                RES_CAPTURE: begin
                    if (rc_tx_payload_valid && rc_tx_payload_ready) begin
                        if (int'(rc_cap_idx_q) < int'(RESULT_BYTES)) begin
                            result_buf_q[rc_cap_idx_q] <= rc_tx_payload_data;
                        end
                        if (rc_cap_idx_q == 5'(RESULT_BYTES - 1)) begin
                            rc_cap_idx_q <= 5'd0;
                            res_state_q  <= RES_TX_WAIT;
                        end else begin
                            rc_cap_idx_q <= rc_cap_idx_q + 5'd1;
                        end
                    end
                end

                RES_TX_WAIT: begin
                    if (!res_tx_launched_q && !err_mode_q && !arb_busy &&
                        ptx_ready && !ptx_tx_busy && !ptx_start) begin
                        res_start_pulse_q <= 1'b1;
                        res_tx_launched_q <= 1'b1;
                    end
                    if (ptx_tx_done && !err_mode_q) begin
                        res_tx_launched_q <= 1'b0;
                        res_state_q       <= RES_IDLE;
                    end
                end

                default: begin
                    res_tx_launched_q <= 1'b0;
                    res_state_q       <= RES_IDLE;
                end
            endcase
        end
    end

    // Single-entry pending error latch so pulses are never lost under backpressure
    always_ff @(posedge clk) begin
        if (rst) begin
            err_pending_q      <= 1'b0;
            err_pending_code_q <= 8'h00;
            err_pending_seq_q  <= 8'h00;
            err_pending_type_q <= 8'h00;
        end else begin
            if (err_consumed_pulse) begin
                err_pending_q <= any_err_pulse;
                if (any_err_pulse) begin
                    err_pending_code_q <= next_err_code;
                    err_pending_seq_q  <= next_err_seq;
                    err_pending_type_q <= next_err_type;
                end
            end else if (any_err_pulse && !err_pending_q) begin
                err_pending_q      <= 1'b1;
                err_pending_code_q <= next_err_code;
                err_pending_seq_q  <= next_err_seq;
                err_pending_type_q <= next_err_type;
            end
        end
    end

    // Error arbiter never interrupts an in-flight RESULT capture or TX
    always_ff @(posedge clk) begin
        if (rst) begin
            arb_state_q        <= ARB_IDLE;
            err_mode_q         <= 1'b0;
            err_seq_q          <= 8'h00;
            err_consumed_pulse <= 1'b0;
            for (int i = 0; i < int'(ERROR_BYTES); i++) begin
                err_payload_q[i] <= 8'h00;
            end
        end else begin
            err_consumed_pulse <= 1'b0;
            case (arb_state_q)
                ARB_IDLE: begin
                    err_mode_q <= 1'b0;
                    if (err_pending_q && (res_state_q == RES_IDLE) && !rc_busy &&
                        ptx_ready && !ptx_tx_busy && !ptx_start) begin
                        err_seq_q          <= err_pending_seq_q;
                        err_payload_q[0]   <= err_pending_code_q;
                        if (ERROR_BYTES > 1) err_payload_q[1] <= err_pending_type_q;
                        if (ERROR_BYTES > 2) err_payload_q[2] <= 8'h00;
                        if (ERROR_BYTES > 3) err_payload_q[3] <= 8'h00;
                        err_mode_q         <= 1'b1;
                        err_consumed_pulse <= 1'b1;
                        arb_state_q        <= ARB_ERR_REQ;
                    end
                end

                ARB_ERR_REQ: begin
                    if (ptx_start && ptx_ready) begin
                        arb_state_q <= ARB_ERR_DATA;
                    end
                end

                ARB_ERR_DATA: begin
                    if (ptx_tx_done) begin
                        arb_state_q <= ARB_ERR_DONE;
                    end
                end

                ARB_ERR_DONE: begin
                    err_mode_q  <= 1'b0;
                    arb_state_q <= ARB_IDLE;
                end

                default: begin
                    err_mode_q  <= 1'b0;
                    arb_state_q <= ARB_IDLE;
                end
            endcase
        end
    end

    assign arb_busy = (arb_state_q != ARB_IDLE);

    assign ptx_start    = err_mode_q ? (arb_state_q == ARB_ERR_REQ) : res_start_pulse_q;
    assign ptx_type     = err_mode_q ? PKT_TYPE_ERROR                  : res_type_q;
    assign ptx_sequence = err_mode_q ? err_seq_q                       : res_seq_q;
    assign ptx_length   = err_mode_q ? 16'(ERROR_BYTES)                : res_len_q;

    always_comb begin
        err_idx = (int'(ptx_payload_index) < int'(ERROR_BYTES))  ? int'(ptx_payload_index) : 0;
        res_idx = (int'(ptx_payload_index) < int'(RESULT_BYTES)) ? int'(ptx_payload_index) : 0;
    end

    assign ptx_payload_valid = err_mode_q ? (arb_state_q == ARB_ERR_DATA) : (res_state_q == RES_TX_WAIT);
    assign ptx_payload_data  = err_mode_q ? err_payload_q[err_idx] : result_buf_q[res_idx];

    assign rc_tx_hdr_ready     = (res_state_q == RES_IDLE) && !err_mode_q && !arb_busy;
    assign rc_tx_payload_ready = (res_state_q == RES_CAPTURE);
    assign rc_tx_done          = !err_mode_q && ptx_tx_done;

    logic       tx_fifo_full;
    logic       tx_fifo_rd_en;
    logic [7:0] tx_fifo_dout;

    logic       uart_tx_start;
    logic [7:0] uart_tx_data;

    assign ptx_tx_ready = !tx_fifo_full;

    cnn_packet_tx u_packet_tx (
        .clk           (clk),
        .rst           (rst),
        .pkt_start     (ptx_start),
        .pkt_type      (ptx_type),
        .pkt_sequence  (ptx_sequence),
        .pkt_length    (ptx_length),
        .pkt_ready     (ptx_ready),
        .payload_data  (ptx_payload_data),
        .payload_valid (ptx_payload_valid),
        .payload_ready (ptx_payload_ready),
        .payload_index (ptx_payload_index),
        .tx_data       (ptx_tx_data),
        .tx_valid      (ptx_tx_valid),
        .tx_ready      (ptx_tx_ready),
        .tx_busy       (ptx_tx_busy),
        .tx_done       (ptx_tx_done)
    );

    sync_fifo #(
        .DATA_WIDTH(8),
        .DEPTH(TX_FIFO_DEPTH)
    ) u_tx_fifo (
        .clk   (clk),
        .rst   (rst),
        .wr_en (ptx_tx_valid && ptx_tx_ready),
        .din   (ptx_tx_data),
        .full  (tx_fifo_full),
        .rd_en (tx_fifo_rd_en),
        .dout  (tx_fifo_dout),
        .empty (tx_fifo_empty)
    );

    assign tx_fifo_rd_en = !tx_fifo_empty && !uart_tx_busy && !uart_tx_start;

    // sync_fifo registers dout: the byte is valid the cycle AFTER rd_en, and
    // holds until the next read. Start the UART on that cycle.
    always_ff @(posedge clk) begin
        if (rst) begin
            uart_tx_start <= 1'b0;
        end else begin
            uart_tx_start <= tx_fifo_rd_en;
        end
    end

    assign uart_tx_data = tx_fifo_dout;

    uart_tx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) u_uart_tx (
        .clk       (clk),
        .rst       (rst),
        .tx_start  (uart_tx_start),
        .tx_data   (uart_tx_data),
        .tx_serial (uart_tx),
        .tx_busy   (uart_tx_busy)
    );

    // -------------------------------------------------------------------------
    // 7. Frozen 4-LED Status Outputs
    // -------------------------------------------------------------------------
    logic err_latched;

    always_ff @(posedge clk) begin
        if (rst) begin
            err_latched <= 1'b0;
        end else if (any_err_pulse || err_pending_q) begin
            err_latched <= 1'b1;
        end else if (((rx_packet_valid && (rx_packet_type == PKT_TYPE_IMAGE) &&
                       !frame_drop && !cnn_busy && !preload_active && !infer_active_q) ||
                      infer_accepted) && !arb_busy) begin
            err_latched <= 1'b0;
        end
    end

    assign led[0] = frame_ready;
    assign led[1] = preload_active || cnn_busy || infer_active_q;
    assign led[2] = (res_state_q != RES_IDLE) || rc_busy || arb_busy || ptx_tx_busy || uart_tx_busy || !tx_fifo_empty;
    assign led[3] = err_latched;

endmodule
