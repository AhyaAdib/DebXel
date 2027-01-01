`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_classifier;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned ACT_BITS          = `CNN_ACT_BITS;
    localparam int unsigned ACC_BITS          = `CNN_ACC_BITS;
    localparam int unsigned LAYER_BITS        = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;
    localparam int unsigned FEATURE_ADDR_BITS = 16;
    localparam int unsigned PARAM_ADDR_BITS   = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1;

    localparam longint unsigned MAX_SEQ_CYCLES = 64'd40_000_000;
    localparam longint unsigned HB_INTERVAL    = 64'd5_000_000;
    localparam int              SNAP_WORDS     = 32;
    localparam string HEX_BASE = "../../../../../../rtl/memory/param";

    logic clk = 0;
    logic rst;

    logic                         start;
    logic [LAYER_BITS-1:0]        start_layer_idx;

    logic                         busy;
    logic                         sequence_done;
    logic                         boundary_wait;
    logic                         classifier_ready;
    logic                         layer_error;
    logic                         mem_error;
    logic                         layer_overflow;

    logic [LAYER_BITS-1:0]        active_layer_idx;

    logic                         input_load_en;
    logic [FEATURE_ADDR_BITS-1:0] input_load_addr;
    logic signed [ACT_BITS-1:0]   input_load_data;
    logic                         input_load_ready;

    int pass_count = 0;
    int fail_count = 0;

    int done_pulses = 0;
    int cls_rdy_pulses = 0;
    int post_done_cls_pulses = 0;
    int post_done_done_pulses = 0;
    bit capture_done_window = 0;

    logic                        final_bank_id;
    logic signed [ACT_BITS-1:0]   snap_bank_a[0:SNAP_WORDS-1];
    logic signed [ACT_BITS-1:0]   snap_bank_b[0:SNAP_WORDS-1];
    int                          nonzero_final_bank_words = 0;

    cnn_multilayer_controller #(
        .ACT_BITS          (ACT_BITS),
        .ACC_BITS          (ACC_BITS),
        .LAYER_IDX_BITS    (LAYER_BITS),
        .FEATURE_ADDR_BITS (FEATURE_ADDR_BITS),
        .PARAM_ADDR_BITS   (PARAM_ADDR_BITS),
        .WEIGHT_INIT_FILE  ({HEX_BASE, "/cnn_weights.hex"}),
        .BIAS_INIT_FILE    ({HEX_BASE, "/cnn_biases.hex"})
    ) dut (
        .clk              (clk),
        .rst              (rst),
        .start            (start),
        .start_layer_idx  (start_layer_idx),
        .busy             (busy),
        .sequence_done    (sequence_done),
        .boundary_wait    (boundary_wait),
        .classifier_ready (classifier_ready),
        .layer_error      (layer_error),
        .mem_error        (mem_error),
        .layer_overflow   (layer_overflow),
        .active_layer_idx (active_layer_idx),
        .input_load_en    (input_load_en),
        .input_load_addr  (input_load_addr),
        .input_load_data  (input_load_data),
        .input_load_ready (input_load_ready)
    );

    always #5 clk = ~clk;

    always @(negedge clk) begin
        if (!rst) begin
            if (sequence_done) begin
                done_pulses++;
                if (capture_done_window) post_done_done_pulses++;
            end
            if (classifier_ready) begin
                cls_rdy_pulses++;
                if (capture_done_window) post_done_cls_pulses++;
            end
        end
    end

    task automatic check(input string name, input logic condition);
        if (condition === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", name);
        end else begin
            fail_count++;
            $error("[FAIL] %s (busy=%b done=%b bwait=%b cls_rdy=%b err=%b mem_err=%b ovf=%b idx=%0d)",
                     name, busy, sequence_done, boundary_wait, classifier_ready,
                     layer_error, mem_error, layer_overflow, active_layer_idx);
        end
    endtask

    task automatic preload_pattern(input int count);
        for (int i = 0; i < count; i++) begin
            @(negedge clk);
            input_load_en   = 1'b1;
            input_load_addr = FEATURE_ADDR_BITS'(i);
            input_load_data = signed'(ACT_BITS'((i % 7) + 1));
            #1;
            if (!input_load_ready)
                $fatal(1, "Preload not ready at addr=%0d", i);
            @(posedge clk);
            #1;
            input_load_en = 1'b0;
        end
    endtask

    task automatic snapshot_banks();
        for (int i = 0; i < SNAP_WORDS; i++) begin
            snap_bank_a[i] = dut.u_feature_buffer.bank_a[i];
            snap_bank_b[i] = dut.u_feature_buffer.bank_b[i];
        end
    endtask

    function automatic int count_nonzero_snapshot(input logic bank_sel);
        int cnt = 0;
        for (int i = 0; i < SNAP_WORDS; i++) begin
            if (bank_sel == 1'b0) begin
                if (snap_bank_a[i] !== '0) cnt++;
            end else begin
                if (snap_bank_b[i] !== '0) cnt++;
            end
        end
        return cnt;
    endfunction

    function automatic bit banks_unchanged();
        for (int i = 0; i < SNAP_WORDS; i++) begin
            if (dut.u_feature_buffer.bank_a[i] !== snap_bank_a[i]) return 1'b0;
            if (dut.u_feature_buffer.bank_b[i] !== snap_bank_b[i]) return 1'b0;
        end
        return 1'b1;
    endfunction

    initial begin
        longint unsigned cyc = 0;
        longint unsigned next_hb = HB_INTERVAL;
        logic [LAYER_BITS-1:0] mid_idx;
        bit mid_start_checked = 0;

        rst             = 1'b1;
        start           = 1'b0;
        start_layer_idx = '0;
        input_load_en   = 1'b0;
        input_load_addr = '0;
        input_load_data = '0;

        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        preload_pattern(16);

        // Launch full sequence from layer 0
        done_pulses = 0;
        cls_rdy_pulses = 0;
        @(negedge clk);
        start_layer_idx = '0;
        start           = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;

        while ((done_pulses == 0) && !layer_error && (cyc < MAX_SEQ_CYCLES)) begin
            @(posedge clk);
            cyc++;

            // D4.3: Mid-run start while busy must not trigger error or clobber active_layer_idx
            if (!mid_start_checked && (cyc == 500_000)) begin
                mid_start_checked = 1'b1;
                mid_idx = active_layer_idx;
                @(negedge clk);
                start_layer_idx = LAYER_BITS'(3);
                start           = 1'b1;
                @(posedge clk);
                #1;
                start = 1'b0;
                check("D4.3 Start while busy keeps busy", busy === 1'b1);
                check("D4.3 Start while busy no error",  layer_error === 1'b0);
                check("D4.3 Layer idx not clobbered",    active_layer_idx == mid_idx);
            end

            if (cyc >= next_hb) begin
                $display("[HB] D4 cyc=%0d idx=%0d ctrl=%0d src=%0d dst=%0d",
                         cyc, active_layer_idx, dut.ctrl_state,
                         dut.u_layer_scheduler.src_bank,
                         dut.u_layer_scheduler.dst_bank);
                next_hb += HB_INTERVAL;
            end
        end

        $display("[DONE] D4 cycles=%0d done=%0d cls_rdy=%0d pooled_bank=%0b err=%b ovf=%b",
                 cyc, done_pulses, cls_rdy_pulses, dut.pooled_bank_reg,
                 layer_error, layer_overflow);

        // D4.1: Single handoff & completion pulses
        check("D4.1 sequence_done pulsed once",    done_pulses == 1);
        check("D4.1 classifier_ready pulsed once", cls_rdy_pulses == 1);
        check("D4.1 Controller idle after handoff",  !busy && !boundary_wait);
        check("D4.1 No layer/mem/overflow errors",   !layer_error && !mem_error && !layer_overflow);

        // D4.2: Final pooled bank retention across post-completion idle clocks
        final_bank_id = dut.pooled_bank_reg;
        snapshot_banks();
        nonzero_final_bank_words = count_nonzero_snapshot(final_bank_id);
        $display("[SNAP] final_bank=%0d nonzero_words_in_first_%0d=%0d",
                 final_bank_id, SNAP_WORDS, nonzero_final_bank_words);
        check("D4.2 Final bank has non-zero pooled data", nonzero_final_bank_words > 0);

        capture_done_window = 1'b1;
        repeat (16) @(posedge clk);
        capture_done_window = 1'b0;

        check("D4.1 No spurious post-done pulses",
              (post_done_cls_pulses == 0) && (post_done_done_pulses == 0));
        check("D4.2 Banks unchanged during idle", banks_unchanged());

        // D4.4: Post-completion preload works cleanly
        check("D4.4 Preload ready after handoff", input_load_ready === 1'b1);
        preload_pattern(4);
        check("D4.4 Post-handoff preload no mem_error", !mem_error && !layer_error);

        $display("\n======================================");
        $display("CLASSIFIER HANDOFF SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "CLASSIFIER HANDOFF TEST FAILED");

        $finish;
    end

    initial begin
        #1000000000;
        $fatal(1, "CLASSIFIER HANDOFF TEST TIMEOUT");
    end

endmodule
