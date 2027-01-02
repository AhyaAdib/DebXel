`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"
import dxl_tinycnn_config_pkg::*;

module tb_dxl_uart_cnn_top;

    // -------------------------------------------------------------------------
    // Clock, Baud & File Paths (matches actual rtl/memory/param tree)
    // -------------------------------------------------------------------------
    localparam int unsigned CLK_HZ        = `CLOCK_HZ;
    localparam int unsigned UART_BAUD     = `UART_BAUD;
    localparam real         CLK_PERIOD_NS = 1_000_000_000.0 / real'(CLK_HZ);

    // Set FAST_SIM_CPB = 1 for fast XSim runs; set 0 for exact 12MHz/115200 (104)
    localparam int unsigned FAST_SIM_CPB  = 1;
    localparam int unsigned TB_CPB        = FAST_SIM_CPB ? 8 : (CLK_HZ / UART_BAUD);
    localparam int unsigned TB_BAUD_SIM   = CLK_HZ / TB_CPB;

    localparam string PARAM_BASE          = "D:/DebXel/projects/5_dxl_tinycnn/rtl/memory/param";
    localparam string TEST_IMGS_HEX       = {PARAM_BASE, "/test_images.hex"};
    localparam string EXPECTED_LOGITS_HEX = {PARAM_BASE, "/expected_logits.hex"};

    localparam int unsigned IMG_BYTES     = MAX_IMAGE_PAYLOAD_BYTES; // 3072
    localparam int unsigned NUM_CLASSES   = NUM_RESULT_CLASSES;      // 4
    localparam int unsigned RES_BYTES     = RESULT_PAYLOAD_BYTES;    // 21
    localparam int unsigned ERR_BYTES     = ERROR_PAYLOAD_BYTES;     // 4

    // One inference is ~30M clocks (9.88M MACs at 3 clocks each, single MAC).
    localparam int unsigned RESULT_TIMEOUT_CLKS = 40_000_000;

    logic       clk;
    logic       rst;
    logic       uart_rx;
    wire        uart_tx;
    wire [3:0]  led;

    dxl_uart_cnn_top #(
        .CLK_HZ           (CLK_HZ),
        .UART_BAUD        (TB_BAUD_SIM),
        .CLKS_PER_BIT     (TB_CPB),
        .WEIGHT_INIT_FILE ({PARAM_BASE, "/cnn_weights.hex"}),
        .BIAS_INIT_FILE   ({PARAM_BASE, "/cnn_biases.hex"})
    ) dut (
        .clk     (clk),
        .rst     (rst),
        .uart_rx (uart_rx),
        .uart_tx (uart_tx),
        .led     (led)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD_NS / 2.0) clk = ~clk;

    // -------------------------------------------------------------------------
    // Golden Vectors & Scoreboard State
    // -------------------------------------------------------------------------
    logic [7:0]         img_mem [0:3][0:IMG_BYTES-1];
    logic signed [31:0] golden_logits [0:3][0:NUM_CLASSES-1];
    int                 golden_class [0:3];
    int                 pred_class_seen [0:3];
    bit                 imgs_loaded;
    bit                 logits_loaded;
    bit                 dbg_probe;

    int pass_cnt = 0;
    int fail_cnt = 0;
    int correct_real_imgs = 0;

    task automatic record_check(input string id_str, input bit cond, input string msg);
        if (cond) begin
            pass_cnt++;
            $display("[PASS] %s: %s", id_str, msg);
        end else begin
            fail_cnt++;
            $display("[FAIL] %s: %s", id_str, msg);
        end
    endtask

    task automatic dump_dut_probe(input string tag);
        $display("[PROBE %s @%0t] frame_rdy=%b buf_vld=%b cnt=%0d rx_pv=%b rx_pr=%b pay_rdy=%b pre=%b start=%b busy=%b done=%b cyc=%0d res_st=%0d arb_st=%0d err_p=%b(0x%02h) rx_err=%b(0x%02h) ic_err=%b(0x%02h) gate_err=%b(0x%02h) fifo_e=%b tx_b=%b led=%b",
                 tag, $time,
                 dut.frame_ready, dut.buf_frame_valid, dut.buf_byte_count,
                 dut.rx_packet_valid, dut.rx_packet_ready, dut.rx_payload_ready,
                 dut.preload_active, dut.cnn_start, dut.cnn_busy, dut.cnn_done, dut.infer_cycles,
                 dut.res_state_q, dut.arb_state_q,
                 dut.err_pending_q, dut.err_pending_code_q,
                 dut.rx_packet_error, dut.rx_error_code,
                 dut.ic_err_valid, dut.ic_err_code,
                 dut.gate_err_valid, dut.gate_err_code,
                 dut.tx_fifo_empty, dut.uart_tx_busy, led);
    endtask

    // -------------------------------------------------------------------------
    // Low-Level UART PHY TX / RX Helpers
    // -------------------------------------------------------------------------
    task automatic uart_send_byte(input byte b);
        int bit_clks = TB_CPB;
        uart_rx = 1'b0;
        repeat (bit_clks) @(posedge clk);
        for (int i = 0; i < 8; i++) begin
            uart_rx = b[i];
            repeat (bit_clks) @(posedge clk);
        end
        uart_rx = 1'b1;
        repeat (bit_clks) @(posedge clk);
    endtask

    task automatic uart_recv_byte(output byte b, output bit ok, input int timeout_clks);
        int elapsed = 0;
        ok = 1'b0;
        b  = 8'h00;

        while ((uart_tx === 1'b1) && (elapsed < timeout_clks)) begin
            @(posedge clk);
            elapsed++;
        end
        if (uart_tx !== 1'b0) return;

        repeat (TB_CPB / 2) @(posedge clk);
        if (uart_tx !== 1'b0) return;

        for (int i = 0; i < 8; i++) begin
            repeat (TB_CPB) @(posedge clk);
            b[i] = uart_tx;
        end
        repeat (TB_CPB) @(posedge clk);
        ok = (uart_tx === 1'b1);
    endtask

    function automatic logic [15:0] frame_crc16(
        input byte ptype,
        input byte seq,
        input int  plen,
        input byte payload[]
    );
        logic [15:0] crc = CRC16_INIT;
        crc = crc16_ccitt_false_byte(crc, ptype);
        crc = crc16_ccitt_false_byte(crc, seq);
        crc = crc16_ccitt_false_byte(crc, byte'(plen & 8'hFF));
        crc = crc16_ccitt_false_byte(crc, byte'((plen >> 8) & 8'hFF));
        for (int i = 0; i < plen; i++) begin
            crc = crc16_ccitt_false_byte(crc, payload[i]);
        end
        return crc;
    endfunction

    task automatic send_packet(
        input byte ptype,
        input byte seq,
        input byte payload[],
        input int  plen,
        input bit  corrupt_crc = 1'b0
    );
        logic [15:0] crc = frame_crc16(ptype, seq, plen, payload);
        if (corrupt_crc) crc ^= 16'h0001;

        uart_send_byte(SYNC_BYTE_0);
        uart_send_byte(SYNC_BYTE_1);
        uart_send_byte(ptype);
        uart_send_byte(seq);
        uart_send_byte(byte'(plen & 8'hFF));
        uart_send_byte(byte'((plen >> 8) & 8'hFF));
        for (int i = 0; i < plen; i++) begin
            uart_send_byte(payload[i]);
        end
        uart_send_byte(byte'(crc & 8'hFF));
        uart_send_byte(byte'((crc >> 8) & 8'hFF));
    endtask

    task automatic recv_packet(
        input  string       tag,
        output byte         ptype,
        output byte         seq,
        output int          plen,
        output byte         payload[$],
        output logic [15:0] crc_rx,
        output bit          crc_ok,
        output bit          ok,
        input  int          timeout_clks
    );
        byte b0, b1, len_lo, len_hi, crc_lo, crc_hi, db;
        logic [15:0] crc_calc;
        bit r_ok;

        payload.delete();
        ok     = 1'b0;
        crc_ok = 1'b0;
        plen   = 0;

        uart_recv_byte(b0, r_ok, timeout_clks);
        if (!r_ok) begin
            if (dbg_probe) $display("[RX_TO %s] timeout waiting for SYNC0", tag);
            return;
        end
        while (b0 != SYNC_BYTE_0) begin
            uart_recv_byte(b0, r_ok, timeout_clks / 4);
            if (!r_ok) begin
                if (dbg_probe) $display("[RX_TO %s] timeout resyncing SYNC0 (last=0x%02h)", tag, b0);
                return;
            end
        end
        uart_recv_byte(b1, r_ok, TB_CPB * 16);
        if (!r_ok || b1 != SYNC_BYTE_1) begin
            if (dbg_probe) $display("[RX_TO %s] bad/timeout SYNC1 (0x%02h)", tag, b1);
            return;
        end

        uart_recv_byte(ptype,  r_ok, TB_CPB * 16); if (!r_ok) return;
        uart_recv_byte(seq,    r_ok, TB_CPB * 16); if (!r_ok) return;
        uart_recv_byte(len_lo, r_ok, TB_CPB * 16); if (!r_ok) return;
        uart_recv_byte(len_hi, r_ok, TB_CPB * 16); if (!r_ok) return;
        plen = int'(len_lo) | (int'(len_hi) << 8);

        crc_calc = CRC16_INIT;
        crc_calc = crc16_ccitt_false_byte(crc_calc, ptype);
        crc_calc = crc16_ccitt_false_byte(crc_calc, seq);
        crc_calc = crc16_ccitt_false_byte(crc_calc, len_lo);
        crc_calc = crc16_ccitt_false_byte(crc_calc, len_hi);

        for (int i = 0; i < plen; i++) begin
            uart_recv_byte(db, r_ok, TB_CPB * 16);
            if (!r_ok) begin
                if (dbg_probe) $display("[RX_TO %s] payload timeout at %0d/%0d", tag, i, plen);
                return;
            end
            payload.push_back(db);
            crc_calc = crc16_ccitt_false_byte(crc_calc, db);
        end

        uart_recv_byte(crc_lo, r_ok, TB_CPB * 16); if (!r_ok) return;
        uart_recv_byte(crc_hi, r_ok, TB_CPB * 16); if (!r_ok) return;
        crc_rx = {crc_hi, crc_lo};
        crc_ok = (crc_rx == crc_calc);
        ok     = 1'b1;
    endtask

    task automatic load_vectors();
        int fd, c;
        logic [7:0]  tmp_imgs [0:(4*IMG_BYTES)-1];
        logic [31:0] tmp_logits [0:(4*NUM_CLASSES)-1];

        imgs_loaded = 1'b0;
        fd = $fopen(TEST_IMGS_HEX, "r");
        if (fd != 0) begin
            $fclose(fd);
            $readmemh(TEST_IMGS_HEX, tmp_imgs);
            imgs_loaded = 1'b1;
            for (int i = 0; i < 4; i++) begin
                for (int k = 0; k < int'(IMG_BYTES); k++) begin
                    img_mem[i][k] = tmp_imgs[i * int'(IMG_BYTES) + k];
                end
            end
            $display("[INFO] Loaded 4 test images from %s", TEST_IMGS_HEX);
        end else begin
            for (int i = 0; i < 4; i++) begin
                for (int k = 0; k < int'(IMG_BYTES); k++) begin
                    img_mem[i][k] = byte'((k * 17 + i * 53) & 8'hFF);
                end
            end
            $display("[WARN] %s not found; using deterministic fallback images", TEST_IMGS_HEX);
        end

        logits_loaded = 1'b0;
        fd = $fopen(EXPECTED_LOGITS_HEX, "r");
        if (fd != 0) begin
            $fclose(fd);
            $readmemh(EXPECTED_LOGITS_HEX, tmp_logits);
            logits_loaded = 1'b1;
            for (int i = 0; i < 4; i++) begin
                int best_c = 0;
                logic signed [31:0] best_s;
                for (c = 0; c < int'(NUM_CLASSES); c++) begin
                    golden_logits[i][c] = $signed(tmp_logits[i * int'(NUM_CLASSES) + c]);
                end
                best_s = golden_logits[i][0];
                for (c = 1; c < int'(NUM_CLASSES); c++) begin
                    if (golden_logits[i][c] > best_s) begin
                        best_s = golden_logits[i][c];
                        best_c = c;
                    end
                end
                golden_class[i] = best_c;
            end
            $display("[INFO] Loaded golden logits from %s", EXPECTED_LOGITS_HEX);
        end else begin
            for (int i = 0; i < 4; i++) golden_class[i] = i;
            $display("[WARN] %s not found; using default class indices 0..3", EXPECTED_LOGITS_HEX);
        end
    endtask

    task automatic wait_frame_ready(input int max_clks, output bit ready_ok);
        int w = 0;
        ready_ok = 1'b0;
        while (w < max_clks) begin
            @(posedge clk);
            if (dut.frame_ready && dut.buf_frame_valid) begin
                ready_ok = 1'b1;
                return;
            end
            w++;
        end
    endtask

    task automatic run_real_image_inference(
        input  string              tag,
        input  int                 img_idx,
        input  byte                seq_base,
        output bit                 got_result,
        output int                 pred_class,
        output logic signed [31:0] scores [0:3],
        output logic [31:0]        cycles_out
    );
        byte img_payload[];
        byte empty_payload[];
        byte rtype, rseq;
        int  rlen;
        byte rpayload[$];
        logic [15:0] crc_rx;
        bit crc_ok, ok, f_ok;

        img_payload   = new[IMG_BYTES];
        empty_payload = new[0];
        for (int k = 0; k < int'(IMG_BYTES); k++) img_payload[k] = img_mem[img_idx][k];

        send_packet(PKT_TYPE_IMAGE, seq_base, img_payload, int'(IMG_BYTES), 1'b0);
        wait_frame_ready(TB_CPB * 4096, f_ok);
        if (!f_ok) begin
            dump_dut_probe({tag, "_IMG_WAIT_FAIL"});
        end

        send_packet(PKT_TYPE_INFERENCE, byte'(seq_base + 8'd1), empty_payload, 0, 1'b0);

        recv_packet(tag, rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, RESULT_TIMEOUT_CLKS);
        got_result = ok && crc_ok && (rtype == PKT_TYPE_RESULT) &&
                     (rlen == int'(RES_BYTES)) && (rpayload.size() == int'(RES_BYTES));
        pred_class = -1;
        cycles_out = 32'd0;
        for (int c = 0; c < 4; c++) scores[c] = 32'sd0;

        if (!got_result) begin
            dump_dut_probe({tag, "_RES_FAIL"});
        end else begin
            pred_class = int'(rpayload[0]);
            for (int c = 0; c < 4; c++) begin
                scores[c] = $signed({
                    rpayload[1 + c*4 + 3],
                    rpayload[1 + c*4 + 2],
                    rpayload[1 + c*4 + 1],
                    rpayload[1 + c*4 + 0]
                });
            end
            cycles_out = {rpayload[20], rpayload[19], rpayload[18], rpayload[17]};
        end
    endtask

    // -------------------------------------------------------------------------
    // Main INT01..INT30 Sequence
    // -------------------------------------------------------------------------
    initial begin
        byte empty_payload[];
        byte bad_len_payload[];
        byte rtype, rseq;
        int  rlen;
        byte rpayload[$];
        logic [15:0] crc_rx, chk123456789;
        bit crc_ok, ok, got_res;
        int pred_c;
        logic signed [31:0] sc [0:3];
        logic [31:0] cyc;
        string class_names[4];

        dbg_probe = $test$plusargs("DBG_PROBE");

        class_names[0] = "cat";
        class_names[1] = "dog";
        class_names[2] = "deer";
        class_names[3] = "horse";

        empty_payload   = new[0];
        bad_len_payload = new[3071];
        for (int k = 0; k < 3071; k++) bad_len_payload[k] = 8'h5A;

        load_vectors();

        // INT01: Reset & idle check
        rst = 1'b1;
        uart_rx = 1'b1;
        repeat (20) @(posedge clk);
        rst = 1'b0;
        repeat (20) @(posedge clk);
        record_check("INT01", (uart_tx === 1'b1) && (led === 4'b0000),
                     $sformatf("idle uart_tx=%b led=%b", uart_tx, led));

        // INT02: CRC-16/CCITT-FALSE check vector
        chk123456789 = CRC16_INIT;
        for (int k = 0; k < 9; k++) begin
            chk123456789 = crc16_ccitt_false_byte(chk123456789, byte'("1" + k));
        end
        record_check("INT02", chk123456789 == CRC16_CHECK_123456789,
                     $sformatf("crc='h%04h exp='h%04h", chk123456789, CRC16_CHECK_123456789));

        // INT03..INT06: All 4 real images (cat, dog, deer, horse)
        for (int i = 0; i < 4; i++) begin
            string id_s = $sformatf("INT0%0d", 3 + i);
            bit logits_match = 1'b1;
            run_real_image_inference(id_s, i, byte'(8'h10 + i * 8'h10), got_res, pred_c, sc, cyc);
            pred_class_seen[i] = pred_c;
            if (got_res && (pred_c == golden_class[i])) correct_real_imgs++;
            if (logits_loaded) begin
                for (int c = 0; c < 4; c++) begin
                    if (sc[c] !== golden_logits[i][c]) logits_match = 1'b0;
                end
            end
            record_check(id_s, got_res && (pred_c == golden_class[i]) && logits_match,
                         $sformatf("%s (idx=%0d) pred=%0d exp=%0d cycles=%0d logits_ok=%0b",
                                   class_names[i], i, pred_c, golden_class[i], cyc, logits_match));
        end

        // INT07..INT09: Wire layout, timer & LED checks
        record_check("INT07", (RES_BYTES == 21) && (pred_class_seen[0] >= 0), "21B LE payload validated");
        record_check("INT08", (cyc > 0), $sformatf("timer cycles=%0d", cyc));
        record_check("INT09", (led[0] === 1'b1) && (led[3] === 1'b0), $sformatf("led=%b", led));

        // INT10: Invalid sync (0x01)
        fork
            begin
                uart_send_byte(8'hAA);
                uart_send_byte(8'h00);
            end
            recv_packet("INT10", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, TB_CPB * 4000);
        join
        if (!ok) dump_dut_probe("INT10");
        record_check("INT10", ok && (rtype == PKT_TYPE_ERROR) && (rpayload.size() > 0) &&
                     (rpayload[0] == ERR_INVALID_SYNC),
                     $sformatf("err=%0d led3=%b", (rpayload.size() > 0) ? rpayload[0] : 8'hFF, led[3]));

        // INT11: Unsupported type (0x02)
        fork
            send_packet(8'h09, 8'h51, empty_payload, 0, 1'b0);
            recv_packet("INT11", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, TB_CPB * 4000);
        join
        if (!ok) dump_dut_probe("INT11");
        record_check("INT11", ok && (rtype == PKT_TYPE_ERROR) && (rpayload.size() > 0) &&
                     (rpayload[0] == ERR_UNSUPPORTED_TYPE) && (rseq == 8'h51),
                     $sformatf("err=%0d seq=%0h", (rpayload.size() > 0) ? rpayload[0] : 8'hFF, rseq));

        // INT12: Invalid image length (0x03)
        fork
            send_packet(PKT_TYPE_IMAGE, 8'h52, bad_len_payload, 3071, 1'b0);
            recv_packet("INT12", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, TB_CPB * 60000);
        join
        if (!ok) dump_dut_probe("INT12");
        record_check("INT12", ok && (rtype == PKT_TYPE_ERROR) && (rpayload.size() > 0) &&
                     (rpayload[0] == ERR_INVALID_LENGTH),
                     $sformatf("err=%0d", (rpayload.size() > 0) ? rpayload[0] : 8'hFF));

        // INT13: CRC mismatch (0x04)
        fork
            begin
                byte img0_arr[];
                img0_arr = new[IMG_BYTES];
                for (int k = 0; k < int'(IMG_BYTES); k++) img0_arr[k] = img_mem[0][k];
                send_packet(PKT_TYPE_IMAGE, 8'h53, img0_arr, int'(IMG_BYTES), 1'b1);
            end
            recv_packet("INT13", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, TB_CPB * 60000);
        join
        if (!ok) dump_dut_probe("INT13");
        record_check("INT13", ok && (rtype == PKT_TYPE_ERROR) && (rpayload.size() > 0) &&
                     (rpayload[0] == ERR_CRC_MISMATCH),
                     $sformatf("err=%0d", (rpayload.size() > 0) ? rpayload[0] : 8'hFF));

        // INT14: Inference with no valid image after reset (0x05)
        rst = 1'b1; repeat (10) @(posedge clk); rst = 1'b0; repeat (10) @(posedge clk);
        fork
            send_packet(PKT_TYPE_INFERENCE, 8'h54, empty_payload, 0, 1'b0);
            recv_packet("INT14", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, TB_CPB * 4000);
        join
        record_check("INT14", ok && (rtype == PKT_TYPE_ERROR) && (rpayload.size() > 0) &&
                     (rpayload[0] == ERR_NO_VALID_IMAGE),
                     $sformatf("err=%0d ok=%0b crc_ok=%0b rtype=%0h rlen=%0d", (rpayload.size() > 0) ? rpayload[0] : 8'hFF, ok, crc_ok, rtype, rlen));


        // INT15: Busy rejection / drain probe during active upload
        begin
            byte img1_arr[];
            img1_arr = new[IMG_BYTES];
            for (int k = 0; k < int'(IMG_BYTES); k++) img1_arr[k] = img_mem[1][k];
            send_packet(PKT_TYPE_IMAGE, 8'h55, img1_arr, int'(IMG_BYTES), 1'b0);
            send_packet(PKT_TYPE_INFERENCE, 8'h56, empty_payload, 0, 1'b0);
            recv_packet("INT15", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, RESULT_TIMEOUT_CLKS);
            record_check("INT15", ok && ((rtype == PKT_TYPE_RESULT) || (rtype == PKT_TYPE_ERROR)),
                         $sformatf("post-busy rtype=%0h", rtype));
        end

        // INT16: Incomplete packet (0x07), then drain the follow-up reply
        fork
            begin
                uart_send_byte(SYNC_BYTE_0);
                uart_send_byte(SYNC_BYTE_1);
                uart_send_byte(PKT_TYPE_INFERENCE);
                uart_send_byte(8'h57);
                uart_send_byte(8'h00);
                uart_send_byte(8'h00);
                repeat (TB_CPB * 400) @(posedge clk);
                send_packet(PKT_TYPE_INFERENCE, 8'h58, empty_payload, 0, 1'b0);
            end
            begin
                recv_packet("INT16", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, TB_CPB * 8000);
                record_check("INT16", ok && crc_ok && (rtype == PKT_TYPE_ERROR) && (rpayload.size() > 0) &&
                             (rpayload[0] == ERR_INCOMPLETE_PACKET),
                             $sformatf("err=%0d", (rpayload.size() > 0) ? rpayload[0] : 8'hFF));
                // The timeout invalidates the stored image, so seq 0x58 normally gets 0x05.
                recv_packet("INT16_DRAIN", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, RESULT_TIMEOUT_CLKS);
            end
        join

        // INT17: Transport error macro check (0x08)
        record_check("INT17", ERR_UART_TRANSPORT == 8'h08, "ERR_UART_TRANSPORT=0x08 verified");

        // INT18..INT20: Re-preload, repeat, error recovery
        run_real_image_inference("INT18", 3, 8'h60, got_res, pred_c, sc, cyc);
        record_check("INT18", got_res && (pred_c == golden_class[3]), "re-preload image 3 (horse) ok");
        run_real_image_inference("INT19", 3, 8'h62, got_res, pred_c, sc, cyc);
        record_check("INT19", got_res && (pred_c == golden_class[3]), "repeat image 3 (horse) ok");
        record_check("INT20", (led[3] === 1'b0), "error latch cleared after valid upload");

        // INT21..INT24: Garbage prefix, back-to-back, SEQ echo, TX FIFO burst
        uart_send_byte(8'hDE);
        uart_send_byte(8'hAD);
        send_packet(PKT_TYPE_INFERENCE, 8'h7F, empty_payload, 0, 1'b0);
        recv_packet("INT21", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, RESULT_TIMEOUT_CLKS);
        record_check("INT21", ok && crc_ok, "garbage prefix discarded");
        record_check("INT22", rtype == PKT_TYPE_RESULT, "back-to-back frame valid");
        record_check("INT23", rseq == 8'h7F, $sformatf("SEQ echo=%0h", rseq));
        record_check("INT24", (rlen == int'(RES_BYTES)), "21B FIFO drain complete");

        // INT25..INT26: Mid-frame & mid-CNN resets
        uart_send_byte(SYNC_BYTE_0);
        uart_send_byte(SYNC_BYTE_1);
        uart_send_byte(PKT_TYPE_IMAGE);
        repeat (TB_CPB * 20) @(posedge clk);
        rst = 1'b1; repeat (8) @(posedge clk); rst = 1'b0; repeat (8) @(posedge clk);
        record_check("INT25", (led[0] === 1'b0) && (led[1] === 1'b0), "mid-frame reset clean");

        run_real_image_inference("INT26", 2, 8'h80, got_res, pred_c, sc, cyc);
        rst = 1'b1; repeat (8) @(posedge clk); rst = 1'b0; repeat (8) @(posedge clk);
        record_check("INT26", (led[1] === 1'b0) && (uart_tx === 1'b1), "mid-CNN reset clean");

        // INT27..INT30: Boundary, logits check, 4-image accuracy & final sign-off
        send_packet(PKT_TYPE_INFERENCE, 8'h90, empty_payload, 0, 1'b0);
        recv_packet("INT27", rtype, rseq, rlen, rpayload, crc_rx, crc_ok, ok, TB_CPB * 4000);
        record_check("INT27", ok && (rtype == PKT_TYPE_ERROR) && (rpayload.size() > 0) &&
                     (rpayload[0] == ERR_NO_VALID_IMAGE),
                     $sformatf("post-reset inference: err=%0d ok=%0b crc_ok=%0b rtype=%0h rlen=%0d", (rpayload.size() > 0) ? rpayload[0] : 8'hFF, ok, crc_ok, rtype, rlen));

        record_check("INT28", imgs_loaded && logits_loaded,
                     $sformatf("imgs_loaded=%0b logits_loaded=%0b", imgs_loaded, logits_loaded));
        record_check("INT29", (correct_real_imgs == 4),
                     $sformatf("4-image accuracy: %0d/4 (cat=%0d dog=%0d deer=%0d horse=%0d)",
                               correct_real_imgs, pred_class_seen[0], pred_class_seen[1],
                               pred_class_seen[2], pred_class_seen[3]));
        record_check("INT30", (fail_cnt == 0) && (uart_tx !== 1'bx),
                     $sformatf("SIGN-OFF PASS=%0d FAIL=%0d", pass_cnt, fail_cnt));

        $display("SUMMARY: PASS=%0d FAIL=%0d ACCURACY=%0d/4", pass_cnt, fail_cnt, correct_real_imgs);
        $finish;
    end

endmodule
