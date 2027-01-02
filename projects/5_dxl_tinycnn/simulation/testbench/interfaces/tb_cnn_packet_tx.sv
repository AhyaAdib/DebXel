`timescale 1ns/1ps
import cnn_packet_pkg::*;

module tb_cnn_packet_tx;

    logic        clk = 0;
    logic        rst;

    logic        pkt_start;
    logic [7:0]  pkt_type;
    logic [7:0]  pkt_sequence;
    logic [15:0] pkt_length;
    logic        pkt_ready;

    logic [7:0]  payload_data;
    logic        payload_valid;
    logic        payload_ready;
    logic [15:0] payload_index;

    logic [7:0]  tx_data;
    logic        tx_valid;
    logic        tx_ready;

    logic        tx_busy;
    logic        tx_done;

    int pass_count = 0;
    int fail_count = 0;

    byte tx_capture[$];
    byte exp_payload_ref[];

    cnn_packet_tx dut (
        .clk           (clk),
        .rst           (rst),
        .pkt_start     (pkt_start),
        .pkt_type      (pkt_type),
        .pkt_sequence  (pkt_sequence),
        .pkt_length    (pkt_length),
        .pkt_ready     (pkt_ready),
        .payload_data  (payload_data),
        .payload_valid (payload_valid),
        .payload_ready (payload_ready),
        .payload_index (payload_index),
        .tx_data       (tx_data),
        .tx_valid      (tx_valid),
        .tx_ready      (tx_ready),
        .tx_busy       (tx_busy),
        .tx_done       (tx_done)
    );

    always #5 clk = ~clk;

    // Drive payload stream indexed by payload_index when len > 0
    always_comb begin
        if ((pkt_length > 16'd0) && (int'(payload_index) < exp_payload_ref.size())) begin
            payload_valid = tx_busy;
            payload_data  = exp_payload_ref[payload_index];
        end else begin
            payload_valid = 1'b0;
            payload_data  = 8'h00;
        end
    end

    function automatic logic [15:0] compute_crc(input byte ptype, input byte seq, input int len, input byte data[]);
        logic [15:0] crc = CRC16_INIT;
        logic [7:0]  len_lo = 8'(len & 16'h00FF);
        logic [7:0]  len_hi = 8'((len >> 8) & 16'h00FF);
        crc = crc16_ccitt_false_byte(crc, ptype);
        crc = crc16_ccitt_false_byte(crc, seq);
        crc = crc16_ccitt_false_byte(crc, len_lo);
        crc = crc16_ccitt_false_byte(crc, len_hi);
        for (int i = 0; i < len; i++)
            crc = crc16_ccitt_false_byte(crc, data[i]);
        return crc;
    endfunction

    task automatic check_cond(input string id, input logic cond);
        if (cond === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", id);
        end else begin
            fail_count++;
            $error("[FAIL] %s (cap=%0d busy=%b done=%b)", id, tx_capture.size(), tx_busy, tx_done);
        end
    endtask

    task automatic run_tx_packet(
        input  byte ptype,
        input  byte seq,
        input  int  len,
        input  byte data[],
        input  bit  stall_tx,
        output bit  frame_ok
    );
        logic [15:0] exp_crc;
        int cyc = 0;
        bit saw_done = 1'b0;

        tx_capture.delete();
        exp_payload_ref = new[len];
        for (int i = 0; i < len; i++)
            exp_payload_ref[i] = data[i];

        while (!pkt_ready && (cyc < 50)) begin
            @(posedge clk);
            #1;
            cyc++;
        end

        @(negedge clk);
        pkt_start    = 1'b1;
        pkt_type     = ptype;
        pkt_sequence = seq;
        pkt_length   = 16'(len);
        tx_ready     = 1'b1;
        @(posedge clk);
        #1;
        @(negedge clk);
        pkt_start    = 1'b0;

        cyc = 0;
        while (!saw_done && (cyc < (len * 6 + 200))) begin
            // stall based on cycle count, not beat count
            tx_ready = stall_tx ? ((cyc % 5) != 0) : 1'b1;
            #1;
            if (tx_valid && tx_ready) // sample BEFORE the edge
                tx_capture.push_back(tx_data);
            @(posedge clk);
            #1;
            if (tx_done)
                saw_done = 1'b1;
            @(negedge clk);
            cyc++;
        end

        tx_ready = 1'b1;
        #1;

        exp_crc = compute_crc(ptype, seq, len, data);
        frame_ok = saw_done && (tx_capture.size() == (6 + len + 2));
        if (frame_ok) begin
            frame_ok &= (tx_capture[0] == SYNC_BYTE_0) && (tx_capture[1] == SYNC_BYTE_1);
            frame_ok &= (tx_capture[2] == ptype) && (tx_capture[3] == seq);
            frame_ok &= (tx_capture[4] == 8'(len & 16'h00FF)) && (tx_capture[5] == 8'((len >> 8) & 16'h00FF));
            for (int i = 0; i < len; i++)
                frame_ok &= (tx_capture[6 + i] == data[i]);
            frame_ok &= (tx_capture[6 + len]     == 8'(exp_crc[7:0]));
            frame_ok &= (tx_capture[6 + len + 1] == 8'(exp_crc[15:8]));
        end
    endtask

    initial begin
        byte empty_buf[];
        byte res21_buf[];
        byte img_buf[];
        bit  ok;

        res21_buf = new[21];
        for (int i = 0; i < 21; i++)
            res21_buf[i] = byte'(i * 7 + 1);

        img_buf = new[MAX_IMAGE_PAYLOAD_BYTES];
        for (int i = 0; i < MAX_IMAGE_PAYLOAD_BYTES; i++)
            img_buf[i] = byte'((i * 5 + (i % 4)) & 8'hFF);

        // TX01: Reset idle
        rst = 1'b1; pkt_start = 1'b0; pkt_type = 8'h00; pkt_sequence = 8'h00;
        pkt_length = 16'd0; tx_ready = 1'b1;
        repeat (3) @(posedge clk);
        #1;
        check_cond("TX01_RESET_IDLE", !tx_valid && !tx_busy && !tx_done && pkt_ready);

        @(negedge clk);
        rst = 1'b0;
        @(posedge clk);
        #1;

        // TX02: 0-byte INFERENCE request frame
        run_tx_packet(PKT_TYPE_INFERENCE, 8'h01, 0, empty_buf, 1'b0, ok);
        check_cond("TX02_ZERO_LEN_INFERENCE", ok);

        // TX03: 21-byte result frame with tx_ready backpressure
        run_tx_packet(PKT_TYPE_RESULT, 8'h2A, 21, res21_buf, 1'b1, ok);
        check_cond("TX03_RESULT_21B_STALLED", ok);

        // TX04: Back-to-back frame immediately after previous completion
        run_tx_packet(PKT_TYPE_ERROR, 8'h99, 0, empty_buf, 1'b0, ok);
        check_cond("TX04_BACK_TO_BACK_ERROR", ok);

        // TX05: Mid-frame reset recovery
        @(negedge clk);
        pkt_start = 1'b1; pkt_type = PKT_TYPE_RESULT; pkt_sequence = 8'h55; pkt_length = 16'd21;
        @(posedge clk);
        #1;
        @(negedge clk);
        pkt_start = 1'b0;
        repeat (4) @(posedge clk);
        #1;
        @(negedge clk);
        rst = 1'b1;
        repeat (2) @(posedge clk);
        #1;
        @(negedge clk);
        rst = 1'b0;
        @(posedge clk);
        #1;
        check_cond("TX05_MIDFRAME_RESET_CLEAN", !tx_valid && !tx_busy && pkt_ready);

        // TX06: Full 3072-byte IMAGE frame with backpressure
        run_tx_packet(PKT_TYPE_IMAGE, 8'h7E, MAX_IMAGE_PAYLOAD_BYTES, img_buf, 1'b1, ok);
        check_cond("TX06_IMAGE_3072B_STALLED", ok);

        $display("TX-TB SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        if (fail_count != 0)
            $fatal(1, "tb_cnn_packet_tx FAILED");
        $finish;
    end

endmodule
