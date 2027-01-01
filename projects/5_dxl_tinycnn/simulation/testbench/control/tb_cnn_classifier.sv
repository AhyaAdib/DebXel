`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_classifier;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned ACT_BITS          = `CNN_ACT_BITS;
    localparam int unsigned ACC_BITS          = `CNN_ACC_BITS;
    localparam int unsigned NUM_CLASSES       = `CNN_NUM_CLASSES;
    localparam int unsigned CLASS_IDX_BITS    = (NUM_CLASSES > 1) ? $clog2(NUM_CLASSES) : 1;
    localparam int unsigned LAYER_BITS        = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;
    localparam int unsigned FEATURE_ADDR_BITS = 16;
    localparam int unsigned PARAM_ADDR_BITS   = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1;

    localparam int unsigned IMG_H             = 32;
    localparam int unsigned IMG_W             = 32;
    localparam int unsigned IMG_C             = 3;
    localparam int unsigned IMG_PIXELS        = IMG_H * IMG_W * IMG_C; // 3072
    localparam int unsigned NUM_TEST_IMAGES   = 4;
    localparam int unsigned TOTAL_IMG_WORDS   = NUM_TEST_IMAGES * IMG_PIXELS;
    localparam int unsigned TOTAL_LOGIT_WORDS = NUM_TEST_IMAGES * NUM_CLASSES;

    localparam bit          RUN_ALL_IMAGES  = 1'b1;
    localparam bit          RUN_REPEAT_TEST = 1'b1;
    localparam int          MAX_RUN_CYCLES    = 100000000;
    localparam int          HEARTBEAT_CYCLES  = 5000000;

    localparam string HEX_BASE    = "../../../../../../rtl/memory/param";
    localparam string IMG_HEX     = "../../../../../../ml/exports/selected/test_images.hex";
    localparam string LOGITS_HEX  = "../../../../../../ml/exports/selected/expected_logits.hex";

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

    logic signed [ACC_BITS-1:0]   class_scores [0:NUM_CLASSES-1];
    logic                         scores_valid;
    logic [CLASS_IDX_BITS-1:0]    predicted_class;
    logic                         argmax_valid;
    logic                         argmax_done;

    logic                         input_load_en;
    logic [FEATURE_ADDR_BITS-1:0] input_load_addr;
    logic signed [ACT_BITS-1:0]   input_load_data;
    logic                         input_load_ready;

    logic signed [ACT_BITS-1:0]   golden_images  [0:TOTAL_IMG_WORDS-1];
    logic signed [ACC_BITS-1:0]   golden_logits  [0:TOTAL_LOGIT_WORDS-1];

    logic signed [ACC_BITS-1:0]   latched_scores [0:NUM_CLASSES-1];
    logic [CLASS_IDX_BITS-1:0]    latched_pred;
    bit                           latched_scores_valid;
    bit                           latched_argmax_valid;
    bit                           latched_argmax_done;
    int                           latch_count = 0;

    logic signed [ACC_BITS-1:0]   img0_scores_run1 [0:NUM_CLASSES-1];
    logic [CLASS_IDX_BITS-1:0]    img0_pred_run1;

    int pass_count = 0;
    int fail_count = 0;
    int done_pulses = 0;
    int err_pulses = 0;
    int ovf_seen = 0;
    int cls_rdy_pulses = 0;
    bit past_reset = 0;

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
        .class_scores     (class_scores),
        .scores_valid     (scores_valid),
        .predicted_class  (predicted_class),
        .argmax_valid     (argmax_valid),
        .argmax_done      (argmax_done),
        .input_load_en    (input_load_en),
        .input_load_addr  (input_load_addr),
        .input_load_data  (input_load_data),
        .input_load_ready (input_load_ready)
    );

    always #5 clk = ~clk;

    always @(posedge clk) begin
        if (rst) begin
            latched_scores_valid <= 1'b0;
            latched_argmax_valid <= 1'b0;
            latched_argmax_done  <= 1'b0;
            latched_pred         <= '0;
            for (int c = 0; c < int'(NUM_CLASSES); c++) begin
                latched_scores[c] <= '0;
            end
        end else if (sequence_done) begin
            for (int c = 0; c < int'(NUM_CLASSES); c++) begin
                latched_scores[c] <= class_scores[c];
            end
            latched_pred         <= predicted_class;
            latched_scores_valid <= scores_valid;
            latched_argmax_valid <= argmax_valid;
            latched_argmax_done  <= argmax_done;
            latch_count          <= latch_count + 1;
        end
    end

    always @(negedge clk) begin
        if (rst) begin
            past_reset <= 1'b0;
        end else if (!past_reset) begin
            past_reset <= 1'b1;
        end else begin
            if (sequence_done)    done_pulses++;
            if (layer_error)      err_pulses++;
            if (layer_overflow)   ovf_seen = 1;
            if (classifier_ready) cls_rdy_pulses++;
        end
    end

    function automatic logic [CLASS_IDX_BITS-1:0] ref_argmax(input int img_idx);
        int best_idx = 0;
        logic signed [ACC_BITS-1:0] best_val;
        best_val = golden_logits[img_idx * NUM_CLASSES];
        for (int c = 1; c < int'(NUM_CLASSES); c++) begin
            logic signed [ACC_BITS-1:0] cand;
            cand = golden_logits[img_idx * NUM_CLASSES + c];
            if (cand > best_val) begin
                best_val = cand;
                best_idx = c;
            end
        end
        return CLASS_IDX_BITS'(best_idx);
    endfunction

    task automatic check(input string name, input logic cond);
        if (cond === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", name);
        end else begin
            fail_count++;
            $error("[FAIL] %s (busy=%b done=%b err=%b mem_err=%b ovf=%b latched_pred=%0d scores_v=%b argmax_v=%b argmax_d=%b)",
                   name, busy, sequence_done, layer_error, mem_error, layer_overflow,
                   latched_pred, latched_scores_valid, latched_argmax_valid, latched_argmax_done);
        end
    endtask

    task automatic wait_for_idle(input int max_cycles, output bit is_idle);
        int w = 0;
        while (busy && (w < max_cycles)) begin
            @(posedge clk);
            w++;
        end
        is_idle = !busy;
    endtask

    task automatic preload_image(input int img_idx, output int accepted_count);
        int i;
        bit idle_ok;
        accepted_count = 0;
        wait_for_idle(100000, idle_ok);
        for (i = 0; i < int'(IMG_PIXELS); i++) begin
            @(negedge clk);
            input_load_en   = 1'b1;
            input_load_addr = FEATURE_ADDR_BITS'(i);
            input_load_data = golden_images[img_idx * IMG_PIXELS + i];
            #1;
            if (input_load_ready)
                accepted_count++;
            @(posedge clk);
            #1;
            input_load_en = 1'b0;
        end
    endtask

    task automatic run_inference_and_wait(
        input  int    img_idx,
        input  int    max_cycles,
        output bit    completed,
        output int    run_done_pulses,
        output int    run_err_pulses
    );
        int cyc = 0;
        int prev_done  = done_pulses;
        int prev_err   = err_pulses;
        int prev_latch = latch_count;
        completed = 0;

        @(negedge clk);
        start           = 1'b1;
        start_layer_idx = '0;
        @(posedge clk);
        #1;
        start = 1'b0;

        while (cyc < max_cycles) begin
            @(posedge clk);
            #1;
            cyc++;
            if ((cyc % HEARTBEAT_CYCLES) == 0) begin
                $display("[DBG] img=%0d cyc=%0d state=%0d layer=%0d busy=%b done=%b err=%b latch=%0d",
                         img_idx, cyc, dut.ctrl_state, active_layer_idx, busy, sequence_done,
                         layer_error, latch_count);
            end
            if ((latch_count > prev_latch) || ((done_pulses - prev_done) >= 1)) begin
                completed = 1;
                break;
            end
            if (layer_error || mem_error)
                break;
        end

        run_done_pulses = done_pulses - prev_done;
        run_err_pulses  = err_pulses  - prev_err;
    endtask

    task automatic verify_against_golden(input int img_idx, input bit save_run1);
        bit scores_match = 1;
        logic [CLASS_IDX_BITS-1:0] exp_cls;
        exp_cls = ref_argmax(img_idx);

        for (int c = 0; c < int'(NUM_CLASSES); c++) begin
            logic signed [ACC_BITS-1:0] exp_val;
            exp_val = golden_logits[img_idx * NUM_CLASSES + c];
            if (save_run1)
                img0_scores_run1[c] = latched_scores[c];
            if (latched_scores[c] !== exp_val) begin
                scores_match = 0;
                $error("[MISMATCH] INT14_IMG%0d class=%0d got=%0d exp=%0d (scores_v=%b argmax_v=%b argmax_d=%b)",
                       img_idx, c, $signed(latched_scores[c]), $signed(exp_val),
                       latched_scores_valid, latched_argmax_valid, latched_argmax_done);
            end
        end
        if (save_run1)
            img0_pred_run1 = latched_pred;

        check($sformatf("INT14_IMG%0d 4 classifier scores exact match", img_idx), scores_match);
        check($sformatf("INT15_IMG%0d argmax matches reference logits", img_idx), latched_pred === exp_cls);
    endtask

    initial begin
        int accepted;
        int img_limit;
        bit ok;
        bit repeat_match;
        int r_done;
        int r_err;
        string img_tag [0:3];

        img_tag[0] = "INT03 Image 0";
        img_tag[1] = "INT04 Image 1";
        img_tag[2] = "INT05 Image 2";
        img_tag[3] = "INT06 Image 3";

        img_limit = RUN_ALL_IMAGES ? int'(NUM_TEST_IMAGES) : 1;

        for (int k = 0; k < TOTAL_IMG_WORDS; k++)   golden_images[k] = '0;
        for (int k = 0; k < TOTAL_LOGIT_WORDS; k++) golden_logits[k] = '0;

        $readmemh(IMG_HEX, golden_images);
        $readmemh(LOGITS_HEX, golden_logits);

        $display("\n======================================");
        $display("INT-TB01..20 GOLDEN VECTOR INTEGRATION TEST (imgs=%0d repeat=%0b)",
                 img_limit, RUN_REPEAT_TEST);
        $display("======================================");

        rst             = 1'b1;
        start           = 1'b0;
        start_layer_idx = '0;
        input_load_en   = 1'b0;
        input_load_addr = '0;
        input_load_data = '0;
        repeat (4) @(posedge clk);
        #1;
        check("INT01 Reset clean idle", !busy && !sequence_done && !layer_error && !mem_error && !layer_overflow);

        @(negedge clk);
        rst = 1'b0;
        @(posedge clk);
        #1;

        for (int img = 0; img < img_limit; img++) begin
            preload_image(img, accepted);
            check($sformatf("INT02 Image %0d preload 3072/3072", img), accepted == int'(IMG_PIXELS));

            run_inference_and_wait(img, MAX_RUN_CYCLES, ok, r_done, r_err);
            check($sformatf("%s inference completes", img_tag[img]), ok);
            check($sformatf("INT16 Image %0d single sequence_done pulse", img), r_done == 1);
            check($sformatf("INT20 Image %0d error-free completion", img),
                  (r_err == 0) && !layer_error && !mem_error && !layer_overflow);

            verify_against_golden(img, (img == 0));
        end

        if (RUN_REPEAT_TEST) begin
            preload_image(0, accepted);
            @(negedge clk);
            start           = 1'b1;
            start_layer_idx = '0;
            @(posedge clk);
            #1;
            start = 1'b0;
            @(negedge clk);
            input_load_en   = 1'b1;
            input_load_addr = FEATURE_ADDR_BITS'(0);
            input_load_data = '0;
            #1;
            check("INT17 Busy blocks input preload", !input_load_ready);
            @(posedge clk);
            #1;
            input_load_en = 1'b0;

            begin
                bit drained;
                wait_for_idle(MAX_RUN_CYCLES, drained);
            end

            preload_image(0, accepted);
            run_inference_and_wait(0, MAX_RUN_CYCLES, ok, r_done, r_err);
            repeat_match = (latched_pred === img0_pred_run1);
            for (int c = 0; c < int'(NUM_CLASSES); c++) begin
                if (latched_scores[c] !== img0_scores_run1[c])
                    repeat_match = 0;
            end
            check("INT18 Repeated inference deterministic", ok && repeat_match && (r_err == 0));

            preload_image(1, accepted);
            @(negedge clk);
            start           = 1'b1;
            start_layer_idx = '0;
            @(posedge clk);
            #1;
            start = 1'b0;
            repeat (20) @(posedge clk);
            @(negedge clk);
            rst = 1'b1;
            repeat (3) @(posedge clk);
            @(negedge clk);
            rst = 1'b0;
            @(posedge clk);
            #1;
            check("INT19 Mid-run reset clean recovery", !busy && !layer_error && !mem_error && input_load_ready);
        end

        $display("\n======================================");
        $display("INT-TB SUMMARY: PASS=%0d FAIL=%0d (ovf_seen=%0d cls_rdy_pulses=%0d latches=%0d)",
                 pass_count, fail_count, ovf_seen, cls_rdy_pulses, latch_count);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "INT-TB INTEGRATION TEST FAILED");

        $finish;
    end

    initial begin
        #12000000000;
        $fatal(1, "INT-TB INTEGRATION TEST TIMEOUT");
    end

endmodule
