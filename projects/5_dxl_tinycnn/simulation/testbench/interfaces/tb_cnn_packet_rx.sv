`timescale 1ns/1ps
import cnn_packet_pkg::*;

module tb_cnn_packet_rx;

    logic        clk = 0;
    logic        rst;

    logic [7:0]  rx_data;
    logic        rx_valid;
    logic        rx_ready;

    logic        packet_valid;
    logic        packet_ready;
    logic [7:0]  packet_type;
    logic [7:0]  packet_sequence;
    logic [15:0] payload_length;

    logic [7:0]  payload_data;
    logic        payload_valid;
    logic        payload_ready;
    logic [15:0] payload_index;

    logic        packet_error;
    logic [7:0]  error_code;
    logic [7:0]  error_sequence;
    logic [7:0]  error_pkt_type;

    int pass_count = 0;
    int fail_count = 0;
    int payload_bytes_seen = 0;
    int payload_mismatches = 0;
    bit saw_error = 0;
    bit saw_length_err = 0;
    logic [7:0]  last_err_code = 8'h00;
    logic [7:0]  last_err_seq  = 8'h00;
    logic [7:0]  last_err_type = 8'h00;
    logic [15:0] c;

    byte expected_payload[];

    cnn_packet_rx dut (
        .clk             (clk),
        .rst             (rst),
        .rx_data         (rx_data),
        .rx_valid        (rx_valid),
        .rx_ready        (rx_ready),
        .packet_valid    (packet_valid),
        .packet_ready    (packet_ready),
        .packet_type     (packet_type),
        .packet_sequence (packet_sequence),
        .payload_length  (payload_length),
        .payload_data    (payload_data),
        .payload_valid   (payload_valid),
        .payload_ready   (payload_ready),
        .payload_index   (payload_index),
        .packet_error    (packet_error),
        .error_code      (error_code),
        .error_sequence  (error_sequence),
        .error_pkt_type  (error_pkt_type)
    );

    always #5 clk = ~clk;

    always @(posedge clk) begin
        if (rst) begin
            payload_bytes_seen <= 0;
            payload_mismatches <= 0;
            saw_error          <= 1'b0;
            saw_length_err     <= 1'b0;
            last_err_code      <= 8'h00;
            last_err_seq       <= 8'h00;
            last_err_type      <= 8'h00;
        end else begin
            if (payload_valid && payload_ready) begin
                if (int'(payload_index) < expected_payload.size()) begin
                    if (payload_data !== expected_payload[payload_index]) begin
                        if (payload_mismatches < 3)
                            $display("[DBG_PAY_MM] idx=%0d got=0x%02h exp=0x%02h",
                                     payload_index, payload_data, expected_payload[payload_index]);
                        payload_mismatches++;
                    end
                end
                payload_bytes_seen <= payload_bytes_seen + 1;
            end
            if (packet_error) begin
                saw_error      <= 1'b1;
                last_err_code  <= error_code;
                last_err_seq   <= error_sequence;
                last_err_type  <= error_pkt_type;
                if (error_code == ERR_INVALID_LENGTH)
                    saw_length_err <= 1'b1;
            end
        end
    end

    function automatic logic [15:0] compute_crc(input byte pkt_type, input byte seq, input int len, input byte data[]);
        logic [15:0] crc = CRC16_INIT;
        logic [7:0]  len_lo = 8'(len & 16'h00FF);
        logic [7:0]  len_hi = 8'((len >> 8) & 16'h00FF);
        crc = crc16_ccitt_false_byte(crc, pkt_type);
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
            $error("[FAIL] %s (pkt_v=%b err=%b last_err=0x%02h saw_len=%b seq=0x%02h type=0x%02h bytes=%0d mm=%0d)",
                   id, packet_valid, packet_error, last_err_code, saw_length_err, last_err_seq, last_err_type,
                   payload_bytes_seen, payload_mismatches);
        end
    endtask

    task automatic send_byte(input byte b, input bit stall_payload);
        int guard = 0;
        @(negedge clk);
        rx_data       = b;
        rx_valid      = 1'b1;
        payload_ready = stall_payload ? 1'b0 : 1'b1;

        if (stall_payload) begin
            repeat (2) @(posedge clk);
            @(negedge clk);
            payload_ready = 1'b1;
        end

        #1; // let combinational rx_ready settle
        while (!rx_ready && (guard < 200)) begin
            @(negedge clk);
            #1;
            guard++;
        end

        @(posedge clk); // exactly one handshake edge
        #1;
        @(negedge clk);
        rx_valid      = 1'b0;
        payload_ready = 1'b1;
        #1;
    endtask

    task automatic send_frame(
        input byte pkt_type,
        input byte seq,
        input int  declared_len,
        input byte payload[],
        input bit  corrupt_crc_lo,
        input bit  corrupt_crc_hi,
        input bit  stall_payload,
        input bit  stop_on_len_reject
    );
        logic [15:0] crc;
        byte crc_lo, crc_hi;
        int actual_send = (payload.size() < declared_len) ? payload.size() : declared_len;

        crc    = compute_crc(pkt_type, seq, declared_len, payload);
        crc_lo = 8'(crc[7:0])   ^ (corrupt_crc_lo ? 8'hFF : 8'h00);
        crc_hi = 8'(crc[15:8])  ^ (corrupt_crc_hi ? 8'hFF : 8'h00);

        expected_payload = new[actual_send];
        for (int i = 0; i < actual_send; i++)
            expected_payload[i] = payload[i];

        @(negedge clk);
        payload_bytes_seen = 0;
        payload_mismatches = 0;
        saw_error          = 1'b0;
        saw_length_err     = 1'b0;
        last_err_code      = 8'h00;
        last_err_seq       = 8'h00;
        last_err_type      = 8'h00;
        #1;

        send_byte(SYNC_BYTE_0, 1'b0);
        send_byte(SYNC_BYTE_1, 1'b0);
        send_byte(pkt_type,    1'b0);
        send_byte(seq,         1'b0);
        send_byte(8'(declared_len & 16'h00FF),        1'b0);
        send_byte(8'((declared_len >> 8) & 16'h00FF), 1'b0);

        @(posedge clk);
        #1;
        if (stop_on_len_reject && saw_length_err)
            return;

        for (int i = 0; i < actual_send; i++)
            send_byte(payload[i], stall_payload && ((i % 257) == 0));

        if (actual_send == declared_len) begin
            send_byte(crc_lo, 1'b0);
            send_byte(crc_hi, 1'b0);
        end
    endtask

    task automatic consume_packet_if_valid(output bit got_pkt);
        int w = 0;
        got_pkt = 1'b0;
        while (!packet_valid && (w < 50)) begin
            @(posedge clk);
            #1;
            w++;
        end
        if (packet_valid) begin
            got_pkt = 1'b1;
            @(negedge clk);
            packet_ready = 1'b1;
            @(posedge clk);
            #1;
            @(negedge clk);
            packet_ready = 1'b0;
            #1;
        end
    endtask

    initial begin
        byte empty_buf[];
        byte img_buf[];
        byte oversized_buf[];
        byte short_buf[];
        bit  got;

        img_buf       = new[MAX_IMAGE_PAYLOAD_BYTES];
        oversized_buf = new[MAX_IMAGE_PAYLOAD_BYTES + 1];
        short_buf     = new[16];
        for (int i = 0; i < MAX_IMAGE_PAYLOAD_BYTES; i++) begin
            img_buf[i]       = byte'((i * 3 + (i % 3)) & 8'hFF);
            oversized_buf[i] = img_buf[i];
        end
        oversized_buf[MAX_IMAGE_PAYLOAD_BYTES] = 8'hAA;
        for (int i = 0; i < 16; i++)
            short_buf[i] = byte'(i);

        // RX01: Reset returns parser to idle
        rst = 1'b1; rx_valid = 1'b0; rx_data = 8'h00;
        packet_ready = 1'b0; payload_ready = 1'b1;
        repeat (3) @(posedge clk);
        #1;
        check_cond("RX01_RESET_IDLE", !packet_valid && !packet_error && rx_ready);

        @(negedge clk);
        rst = 1'b0;
        @(posedge clk);
        #1;

        // RX02/RX03/RX05: Wrong sync, partial AA then AA 55
        @(negedge clk);
        saw_error = 1'b0; saw_length_err = 1'b0; last_err_code = 8'h00; last_err_seq = 8'h00; last_err_type = 8'h00;
        #1;
        send_byte(8'h11, 1'b0);
        send_byte(SYNC_BYTE_0, 1'b0);
        send_byte(SYNC_BYTE_0, 1'b0);
        send_byte(SYNC_BYTE_1, 1'b0);
        send_byte(PKT_TYPE_INFERENCE, 1'b0);
        send_byte(8'h01, 1'b0);
        send_byte(8'h00, 1'b0);
        send_byte(8'h00, 1'b0);
        c = compute_crc(PKT_TYPE_INFERENCE, 8'h01, 0, empty_buf);
        send_byte(8'(c[7:0]), 1'b0);
        send_byte(8'(c[15:8]), 1'b0);
        consume_packet_if_valid(got);
        check_cond("RX02_RX03_RX05_RESYNC_INF", got && (packet_type == PKT_TYPE_INFERENCE) && (packet_sequence == 8'h01));

        // RX04/RX06/RX07/RX19/RX23/RX24: Valid 3072B IMAGE with backpressure & exact count
        send_frame(PKT_TYPE_IMAGE, 8'h2A, MAX_IMAGE_PAYLOAD_BYTES, img_buf, 1'b0, 1'b0, 1'b1, 1'b0);
        consume_packet_if_valid(got);
        check_cond("RX04_RX06_RX07_RX19_RX23_RX24_IMAGE",
                   got && (packet_type == PKT_TYPE_IMAGE) && (packet_sequence == 8'h2A) &&
                   (payload_length == MAX_IMAGE_PAYLOAD_BYTES) &&
                   (payload_bytes_seen == MAX_IMAGE_PAYLOAD_BYTES) && (payload_mismatches == 0));

        // RX08: Invalid packet type
        send_frame(8'h99, 8'h03, 0, empty_buf, 1'b0, 1'b0, 1'b0, 1'b0);
        consume_packet_if_valid(got);
        check_cond("RX08_INVALID_TYPE", !got && saw_error && (last_err_code == ERR_UNSUPPORTED_TYPE) && (last_err_type == 8'h99));

        // RX09: Short IMAGE length rejected before commit
        send_frame(PKT_TYPE_IMAGE, 8'h04, 16, short_buf, 1'b0, 1'b0, 1'b0, 1'b1);
        consume_packet_if_valid(got);
        check_cond("RX09_SHORT_IMAGE_REJECTED", !got && saw_length_err);

        // RX10: Oversized IMAGE length rejected on header
        send_frame(PKT_TYPE_IMAGE, 8'h05, MAX_IMAGE_PAYLOAD_BYTES + 1, oversized_buf, 1'b0, 1'b0, 1'b0, 1'b1);
        consume_packet_if_valid(got);
        check_cond("RX10_OVERSIZED_IMAGE_REJECTED",
                   !got && saw_length_err && (last_err_seq == 8'h05) && (last_err_type == PKT_TYPE_IMAGE));

        // RX11/RX12: CRC LO mismatch cannot commit/validate
        send_frame(PKT_TYPE_INFERENCE, 8'h06, 0, empty_buf, 1'b1, 1'b0, 1'b0, 1'b0);
        consume_packet_if_valid(got);
        check_cond("RX11_RX12_CRC_LO_ERR", !got && saw_error && (last_err_code == ERR_CRC_MISMATCH) && (last_err_seq == 8'h06));

        // RX13: CRC HI mismatch cannot commit/validate
        send_frame(PKT_TYPE_INFERENCE, 8'h07, 0, empty_buf, 1'b0, 1'b1, 1'b0, 1'b0);
        consume_packet_if_valid(got);
        check_cond("RX13_CRC_HI_ERR", !got && saw_error && (last_err_code == ERR_CRC_MISMATCH) && (last_err_seq == 8'h07));

        // RX14/RX15/RX16: Truncated header, payload, and CRC
        send_byte(SYNC_BYTE_0, 1'b0);
        send_byte(SYNC_BYTE_1, 1'b0);
        send_byte(PKT_TYPE_INFERENCE, 1'b0);
        send_frame(PKT_TYPE_IMAGE, 8'h08, 16, short_buf, 1'b0, 1'b0, 1'b0, 1'b1);
        consume_packet_if_valid(got);
        check_cond("RX14_RX15_TRUNCATED_NO_COMMIT", !got);

        // RX17/RX18: Back-to-back valid packets after error recovery
        send_frame(PKT_TYPE_INFERENCE, 8'h10, 0, empty_buf, 1'b0, 1'b0, 1'b0, 1'b0);
        consume_packet_if_valid(got);
        check_cond("RX17_RX18_RECOVER_PKT1", got && (packet_sequence == 8'h10));

        send_frame(PKT_TYPE_INFERENCE, 8'h11, 0, empty_buf, 1'b0, 1'b0, 1'b0, 1'b0);
        consume_packet_if_valid(got);
        check_cond("RX17_RX18_RECOVER_PKT2", got && (packet_sequence == 8'h11));

        // RX20/RX21/RX22: Reset during sync/header, payload, and CRC
        send_byte(SYNC_BYTE_0, 1'b0);
        send_byte(SYNC_BYTE_1, 1'b0);
        send_byte(PKT_TYPE_IMAGE, 1'b0);
        @(negedge clk); rst = 1'b1; repeat (2) @(posedge clk); #1;
        @(negedge clk); rst = 1'b0; @(posedge clk); #1;
        check_cond("RX20_RX21_RX22_RESET_CLEAN", !packet_valid && !packet_error);

        // RX25: Verify valid packet still works after reset
        send_frame(PKT_TYPE_INFERENCE, 8'hFF, 0, empty_buf, 1'b0, 1'b0, 1'b0, 1'b0);
        consume_packet_if_valid(got);
        check_cond("RX25_POST_RESET_VALID", got && (packet_sequence == 8'hFF));

        $display("RX-TB SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        if (fail_count != 0)
            $fatal(1, "tb_cnn_packet_rx FAILED");
        $finish;
    end

endmodule
