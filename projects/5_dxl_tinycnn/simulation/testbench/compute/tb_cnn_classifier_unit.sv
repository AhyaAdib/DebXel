`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_classifier_unit;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned ACT_BITS         = `CNN_ACT_BITS;
    localparam int unsigned WEIGHT_BITS      = `CNN_WEIGHT_BITS;
    localparam int unsigned ACC_BITS         = `CNN_ACC_BITS;
    localparam int unsigned LAYER_IDX_BITS   = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;
    localparam int unsigned ADDR_BITS        = 16;
    localparam int unsigned PARAM_ADDR_BITS  = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1;
    localparam int unsigned NUM_CLASSES      = `CNN_NUM_CLASSES;
    localparam int unsigned NUM_FEATURES     = 1024;
    localparam int unsigned CLASSIFIER_LAYER = 6;
    localparam int unsigned SHIFT_BITS       = `CNN_FRAC_BITS;

    logic clk = 0;
    logic rst;

    logic                              start;
    logic                              busy;
    logic                              done;
    logic                              error;
    logic                              overflow;

    logic                              feature_rd_en;
    logic [ADDR_BITS-1:0]              feature_rd_addr;
    logic signed [ACT_BITS-1:0]        feature_rd_data;
    logic                              feature_rd_valid;
    logic                              feature_rd_error;

    logic [LAYER_IDX_BITS-1:0]         param_layer_idx;
    logic                              param_is_bias;
    logic [PARAM_ADDR_BITS-1:0]        param_local_addr;
    logic                              param_rd_en;
    logic signed [ACC_BITS-1:0]        param_data;
    logic                              param_valid;
    logic                              param_error;

    logic signed [ACC_BITS-1:0]        class_scores [0:NUM_CLASSES-1];
    logic                              scores_valid;

    // Backing arrays for deterministic synthetic golden verification
    logic signed [ACT_BITS-1:0]        feat_mem   [0:NUM_FEATURES-1];
    logic signed [WEIGHT_BITS-1:0]     weight_mem [0:NUM_CLASSES*NUM_FEATURES-1];
    logic signed [ACC_BITS-1:0]        bias_mem   [0:NUM_CLASSES-1];

    // Response delay / fault-injection controls
    int feat_delay_cycles;
    int param_delay_cycles;
    bit inject_feat_err_en;
    int inject_feat_err_addr;
    bit inject_param_err_en;
    int inject_param_err_addr;

    // Pending request queues (1-deep per interface, matching sequential classifier)
    bit                          feat_pending;
    int                          feat_wait_cnt;
    logic [ADDR_BITS-1:0]        feat_pending_addr;

    bit                          param_pending;
    int                          param_wait_cnt;
    logic                        param_pending_is_bias;
    logic [PARAM_ADDR_BITS-1:0]  param_pending_addr;
    logic [LAYER_IDX_BITS-1:0]   param_pending_layer;

    // Address-coverage trackers
    bit                          saw_feat_0;
    bit                          saw_feat_1023;
    bit                          saw_w_cls0_0;
    bit                          saw_w_cls3_last;
    int                          bias_rd_count;
    int                          feat_rd_count;
    int                          weight_rd_count;
    int                          done_pulses;
    int                          err_pulses;

    int pass_count = 0;
    int fail_count = 0;

    cnn_classifier #(
        .ACT_BITS         (ACT_BITS),
        .WEIGHT_BITS      (WEIGHT_BITS),
        .ACC_BITS         (ACC_BITS),
        .LAYER_IDX_BITS   (LAYER_IDX_BITS),
        .ADDR_BITS        (ADDR_BITS),
        .PARAM_ADDR_BITS  (PARAM_ADDR_BITS),
        .NUM_CLASSES      (NUM_CLASSES),
        .NUM_FEATURES     (NUM_FEATURES),
        .CLASSIFIER_LAYER (CLASSIFIER_LAYER),
        .SHIFT_BITS       (SHIFT_BITS)
    ) dut (
        .clk              (clk),
        .rst              (rst),
        .start            (start),
        .busy             (busy),
        .done             (done),
        .error            (error),
        .overflow         (overflow),
        .feature_rd_en    (feature_rd_en),
        .feature_rd_addr  (feature_rd_addr),
        .feature_rd_data  (feature_rd_data),
        .feature_rd_valid (feature_rd_valid),
        .feature_rd_error (feature_rd_error),
        .param_layer_idx  (param_layer_idx),
        .param_is_bias    (param_is_bias),
        .param_local_addr (param_local_addr),
        .param_rd_en      (param_rd_en),
        .param_data       (param_data),
        .param_valid      (param_valid),
        .param_error      (param_error),
        .class_scores     (class_scores),
        .scores_valid     (scores_valid)
    );

    always #5 clk = ~clk;

    // Independent synchronous feature-buffer & parameter-manager responders
    always_ff @(posedge clk) begin
        if (rst) begin
            feature_rd_data   <= '0;
            feature_rd_valid  <= 1'b0;
            feature_rd_error  <= 1'b0;
            param_data        <= '0;
            param_valid       <= 1'b0;
            param_error       <= 1'b0;
            feat_pending      <= 1'b0;
            feat_wait_cnt     <= 0;
            feat_pending_addr <= '0;
            param_pending     <= 1'b0;
            param_wait_cnt    <= 0;
            param_pending_is_bias <= 1'b0;
            param_pending_addr    <= '0;
            param_pending_layer   <= '0;
        end else begin
            feature_rd_valid <= 1'b0;
            feature_rd_error <= 1'b0;
            param_valid      <= 1'b0;
            param_error      <= 1'b0;

            // Accept feature read request
            if (feature_rd_en) begin
                feat_pending      <= 1'b1;
                feat_pending_addr <= feature_rd_addr;
                feat_wait_cnt     <= feat_delay_cycles;
            end

            // Drive feature read response
            if (feat_pending) begin
                if (feat_wait_cnt > 0) begin
                    feat_wait_cnt <= feat_wait_cnt - 1;
                end else begin
                    feat_pending <= 1'b0;
                    if (int'(feat_pending_addr) >= int'(NUM_FEATURES)) begin
                        feature_rd_error <= 1'b1;
                    end else if (inject_feat_err_en && (int'(feat_pending_addr) == inject_feat_err_addr)) begin
                        feature_rd_error <= 1'b1;
                    end else begin
                        feature_rd_data  <= feat_mem[int'(feat_pending_addr)];
                        feature_rd_valid <= 1'b1;
                    end
                end
            end

            // Accept parameter read request
            if (param_rd_en) begin
                param_pending         <= 1'b1;
                param_pending_is_bias <= param_is_bias;
                param_pending_addr    <= param_local_addr;
                param_pending_layer   <= param_layer_idx;
                param_wait_cnt        <= param_delay_cycles;
            end

            // Drive parameter read response
            if (param_pending) begin
                if (param_wait_cnt > 0) begin
                    param_wait_cnt <= param_wait_cnt - 1;
                end else begin
                    param_pending <= 1'b0;
                    if (int'(param_pending_layer) != int'(CLASSIFIER_LAYER)) begin
                        param_error <= 1'b1;
                    end else if (inject_param_err_en && !param_pending_is_bias &&
                                 (int'(param_pending_addr) == inject_param_err_addr)) begin
                        param_error <= 1'b1;
                    end else if (param_pending_is_bias) begin
                        if (int'(param_pending_addr) >= int'(NUM_CLASSES)) begin
                            param_error <= 1'b1;
                        end else begin
                            param_data  <= bias_mem[int'(param_pending_addr)];
                            param_valid <= 1'b1;
                        end
                    end else begin
                        if (int'(param_pending_addr) >= int'(NUM_CLASSES * NUM_FEATURES)) begin
                            param_error <= 1'b1;
                        end else begin
                            param_data  <= ACC_BITS'(weight_mem[int'(param_pending_addr)]);
                            param_valid <= 1'b1;
                        end
                    end
                end
            end
        end
    end

    // Monitor address coverage & pulses
    always @(negedge clk) begin
        if (!rst) begin
            if (done)  done_pulses++;
            if (error) err_pulses++;

            if (feature_rd_en) begin
                feat_rd_count++;
                if (int'(feature_rd_addr) == 0)                    saw_feat_0 = 1'b1;
                if (int'(feature_rd_addr) == int'(NUM_FEATURES-1)) saw_feat_1023 = 1'b1;
            end

            if (param_rd_en) begin
                if (param_is_bias) begin
                    bias_rd_count++;
                end else begin
                    weight_rd_count++;
                    if (int'(param_local_addr) == 0)
                        saw_w_cls0_0 = 1'b1;
                    if (int'(param_local_addr) == int'(NUM_CLASSES * NUM_FEATURES - 1))
                        saw_w_cls3_last = 1'b1;
                end
            end
        end
    end

    task automatic check(input string name, input logic cond);
        if (cond === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", name);
        end else begin
            fail_count++;
            $error("[FAIL] %s (busy=%b done=%b err=%b ovf=%b scores_v=%b)",
                     name, busy, done, error, overflow, scores_valid);
        end
    endtask

    task automatic clear_trackers();
        feat_delay_cycles     = 0;
        param_delay_cycles    = 0;
        inject_feat_err_en    = 1'b0;
        inject_feat_err_addr  = 0;
        inject_param_err_en   = 1'b0;
        inject_param_err_addr = 0;
        saw_feat_0            = 1'b0;
        saw_feat_1023         = 1'b0;
        saw_w_cls0_0          = 1'b0;
        saw_w_cls3_last       = 1'b0;
        bias_rd_count         = 0;
        feat_rd_count         = 0;
        weight_rd_count       = 0;
        done_pulses           = 0;
        err_pulses            = 0;
    endtask

    // Reference integer dot-product with bias applied once (matches cnn_mac contract)
    function automatic logic signed [ACC_BITS-1:0] ref_score(input int c);
        longint signed acc;
        acc = longint'(bias_mem[c]);
        for (int i = 0; i < int'(NUM_FEATURES); i++) begin
            acc += longint'(feat_mem[i]) * longint'(weight_mem[c * NUM_FEATURES + i]);
        end
        return ACC_BITS'(acc);
    endfunction

    task automatic run_inference(input string label, input int max_cycles = 200_000);
        int cyc = 0;
        done_pulses = 0;
        err_pulses  = 0;

        @(negedge clk);
        start = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;

        while ((done_pulses == 0) && (err_pulses == 0) && (cyc < max_cycles)) begin
            @(posedge clk);
            cyc++;
        end
        $display("[RUN] %s cyc=%0d done=%0d err=%0d feat_rd=%0d w_rd=%0d bias_rd=%0d",
                 label, cyc, done_pulses, err_pulses, feat_rd_count, weight_rd_count, bias_rd_count);
    endtask

    initial begin
        logic signed [ACC_BITS-1:0] exp_s [0:NUM_CLASSES-1];
        int mismatches;

        rst   = 1'b1;
        start = 1'b0;
        clear_trackers();

        for (int i = 0; i < int'(NUM_FEATURES); i++) feat_mem[i] = '0;
        for (int i = 0; i < int'(NUM_CLASSES*NUM_FEATURES); i++) weight_mem[i] = '0;
        for (int i = 0; i < int'(NUM_CLASSES); i++) bias_mem[i] = '0;

        repeat (4) @(posedge clk);
        #1;
        // CLS01: Reset clears status and scores
        check("CLS01 Reset clears status",
              !busy && !done && !error && !scores_valid &&
              (class_scores[0] == 0) && (class_scores[3] == 0));

        @(negedge clk);
        rst = 1'b0;

        // Load deterministic mixed-sign pattern for CLS02-CLS11, CLS16, CLS17, CLS20
        for (int i = 0; i < int'(NUM_FEATURES); i++)
            feat_mem[i] = ACT_BITS'($signed((i % 17) - 8));
        for (int c = 0; c < int'(NUM_CLASSES); c++) begin
            bias_mem[c] = ACC_BITS'($signed((c + 1) * 100 - 250));
            for (int i = 0; i < int'(NUM_FEATURES); i++)
                weight_mem[c * NUM_FEATURES + i] = WEIGHT_BITS'($signed(((i + c * 3) % 11) - 5));
        end

        // Asymmetric latencies (CLS12)
        feat_delay_cycles  = 0;
        param_delay_cycles = 2;

        @(negedge clk);
        start = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;
        check("CLS02 Start asserts busy", busy === 1'b1);

        // CLS21: Start while busy must not break active run
        repeat (5) @(posedge clk);
        @(negedge clk);
        start = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;
        check("CLS21 Start while busy keeps busy", busy === 1'b1);

        // Wait for completion
        begin
            int cyc = 0;
            while ((done_pulses == 0) && (err_pulses == 0) && (cyc < 200_000)) begin
                @(posedge clk);
                cyc++;
            end
        end

        check("CLS20 Single done pulse",      (done_pulses == 1) && (err_pulses == 0));
        check("CLS03 First feature addr 0",   saw_feat_0);
        check("CLS04 Last feature addr 1023", saw_feat_1023);
        check("CLS05 Class 0 weight addr 0",  saw_w_cls0_0);
        check("CLS06 Class 3 last weight",    saw_w_cls3_last);
        check("CLS07/CLS08 Bias read 4x",     bias_rd_count == int'(NUM_CLASSES));
        check("CLS16 scores_valid high",      scores_valid === 1'b1);

        mismatches = 0;
        for (int c = 0; c < int'(NUM_CLASSES); c++) begin
            exp_s[c] = ref_score(c);
            if (class_scores[c] !== exp_s[c]) begin
                $display("[MISMATCH] c=%0d got=%0d exp=%0d", c, class_scores[c], exp_s[c]);
                mismatches++;
            end
        end
        check("CLS09-12/CLS17 Exact integer match", mismatches == 0);

        // CLS22: Repeated inference with new values (no stale state)
        clear_trackers();
        for (int c = 0; c < int'(NUM_CLASSES); c++) bias_mem[c] = ACC_BITS'($signed(c * 10));
        for (int i = 0; i < int'(NUM_FEATURES); i++) feat_mem[i] = 16'sd1;
        for (int c = 0; c < int'(NUM_CLASSES); c++)
            for (int i = 0; i < int'(NUM_FEATURES); i++)
                weight_mem[c * NUM_FEATURES + i] = WEIGHT_BITS'($signed(c + 1));

        run_inference("CLS22_REPEAT");
        mismatches = 0;
        for (int c = 0; c < int'(NUM_CLASSES); c++) begin
            exp_s[c] = ref_score(c);
            if (class_scores[c] !== exp_s[c]) mismatches++;
        end
        check("CLS22 Repeat run matches golden", (done_pulses == 1) && (mismatches == 0));

        // CLS13: Feature read error
        clear_trackers();
        inject_feat_err_en   = 1'b1;
        inject_feat_err_addr = 3;
        run_inference("CLS13_FEAT_ERR", 5000);
        check("CLS13 Feature error reported", (err_pulses == 1) && (done_pulses == 0));

        // CLS14: Parameter read error
        clear_trackers();
        inject_param_err_en   = 1'b1;
        inject_param_err_addr = 2;
        run_inference("CLS14_PARAM_ERR", 5000);
        check("CLS14 Param error reported", (err_pulses == 1) && (done_pulses == 0));

        // CLS19: Reset mid-computation
        clear_trackers();
        @(negedge clk);
        start = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;
        repeat (12) @(posedge clk);
        @(negedge clk);
        rst = 1'b1;
        @(posedge clk);
        #1;
        check("CLS19 Mid-run reset clears busy", !busy && !done && !error && !scores_valid);
        @(negedge clk);
        rst = 1'b0;

        $display("\n======================================");
        $display("CLASSIFIER UNIT SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "CLASSIFIER UNIT TB FAILED");

        $finish;
    end

endmodule
