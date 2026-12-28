`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_conv_engine;

    import dxl_tinycnn_config_pkg::*;

    localparam int ACT_BITS          = `CNN_ACT_BITS;
    localparam int WEIGHT_BITS       = `CNN_WEIGHT_BITS;
    localparam int ACC_BITS          = `CNN_ACC_BITS;
    localparam int LAYER_IDX_BITS    = (`CNN_NUM_LAYERS > 1)    ? $clog2(`CNN_NUM_LAYERS)    : 1;
    localparam int PARAM_ADDR_BITS   = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1;
    localparam int FEATURE_ADDR_BITS = 16;

    localparam int TEST_LAYER       = 0;
    localparam int TEST_H           = 32;
    localparam int TEST_W           = 32;
    localparam int TEST_IN_CH       = 3;
    localparam int TEST_OUT_CH      = 16;
    localparam int TEST_KERNEL      = 3;
    localparam int EXPECTED_OUTPUTS = TEST_H * TEST_W * TEST_OUT_CH;

    logic clk = 0;
    logic rst;
    logic start;
    logic [LAYER_IDX_BITS-1:0] layer_idx;

    logic busy;
    logic layer_done;
    logic layer_error;
    logic layer_overflow;

    logic                           feature_rd_en;
    logic [FEATURE_ADDR_BITS-1:0]   feature_rd_addr;
    logic signed [ACT_BITS-1:0]     feature_rd_data;
    logic                           feature_rd_valid;

    logic                           feature_wr_en;
    logic                           feature_wr_ready;
    logic [FEATURE_ADDR_BITS-1:0]   feature_wr_addr;
    logic signed [ACT_BITS-1:0]     feature_wr_data;

    logic [LAYER_IDX_BITS-1:0]      param_layer_idx;
    logic                           param_is_bias;
    logic [PARAM_ADDR_BITS-1:0]     param_local_addr;
    logic                           param_rd_en;
    logic signed [ACC_BITS-1:0]     param_data;
    logic                           param_valid;
    logic                           param_error;

    integer max_cycles      = 5000000;
    integer stop_cyc        = 0; // >0 to stop early for debug
    integer pass_count      = 0;
    integer fail_count      = 0;
    integer sb_pass_count   = 0;
    integer sb_fail_count   = 0;
    integer output_count    = 0;
    integer done_pulses     = 0;
    integer overflow_events = 0;
    integer rd_events       = 0;
    bit     scoreboard_en   = 1'b0;
    bit     layer_done_q    = 1'b0;

    bit     seen_ch0;
    bit     seen_ch_last;
    bit     seen_tl_pad;
    bit     seen_center;
    bit     seen_br_pad;
    bit     seen_bias_ch0;
    bit     seen_bias_ch_last;
    bit     seen_relu_clip;
    bit     seen_rgb_addr;
    bit     seen_ohwi_addr;

    bit [EXPECTED_OUTPUTS-1:0] seen;

    always #5 clk = ~clk;

    cnn_conv_engine dut (
        .clk              (clk),
        .rst              (rst),
        .start            (start),
        .layer_idx        (layer_idx),
        .busy             (busy),
        .layer_done       (layer_done),
        .layer_error      (layer_error),
        .layer_overflow   (layer_overflow),
        .feature_rd_en    (feature_rd_en),
        .feature_rd_addr  (feature_rd_addr),
        .feature_rd_data  (feature_rd_data),
        .feature_rd_valid (feature_rd_valid),
        .feature_wr_en    (feature_wr_en),
        .feature_wr_ready (feature_wr_ready),
        .feature_wr_addr  (feature_wr_addr),
        .feature_wr_data  (feature_wr_data),
        .param_layer_idx  (param_layer_idx),
        .param_is_bias    (param_is_bias),
        .param_local_addr (param_local_addr),
        .param_rd_en      (param_rd_en),
        .param_data       (param_data),
        .param_valid      (param_valid),
        .param_error      (param_error)
    );

    // Deterministic memory models
    function automatic integer model_feature(input integer address);
        return (address % 7) + 1;
    endfunction

    function automatic integer model_weight(input integer address);
        return (address % 5) - 2;
    endfunction

    function automatic integer model_bias(input integer address);
        return address - 8;
    endfunction

    always_ff @(posedge clk) begin
        if (rst) begin
            param_valid <= 1'b0;
            param_data  <= '0;
        end else begin
            param_valid <= param_rd_en;
            if (param_rd_en) begin
                param_data <= param_is_bias
                    ? ACC_BITS'(model_bias(param_local_addr))
                    : ACC_BITS'(model_weight(param_local_addr));
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            feature_rd_valid <= 1'b0;
            feature_rd_data  <= '0;
        end else begin
            feature_rd_valid <= feature_rd_en;
            if (feature_rd_en)
                feature_rd_data <= ACT_BITS'(model_feature(feature_rd_addr));
        end
    end

    assign param_error      = 1'b0;
    assign feature_wr_ready = 1'b1;

    // Independent golden reference
    function automatic integer round_nearest(input integer value);
        integer magnitude;
        if (value < 0) begin
            magnitude = -value;
            return -((magnitude + 64) / 128);
        end
        return (value + 64) / 128;
    endfunction

    function automatic integer reference_output(
        input integer output_y,
        input integer output_x,
        input integer output_ch
    );
        integer ky, kx, ic;
        integer input_y, input_x, input_addr, weight_addr;
        integer accumulator, quantized;

        accumulator = model_bias(output_ch);

        for (ky = 0; ky < TEST_KERNEL; ky++) begin
            for (kx = 0; kx < TEST_KERNEL; kx++) begin
                input_y = output_y + ky - 1;
                input_x = output_x + kx - 1;

                for (ic = 0; ic < TEST_IN_CH; ic++) begin
                    if (input_y >= 0 && input_y < TEST_H && input_x >= 0 && input_x < TEST_W) begin
                        input_addr  = ((input_y * TEST_W) + input_x) * TEST_IN_CH + ic;
                        weight_addr = (((output_ch * TEST_KERNEL + ky) * TEST_KERNEL + kx) * TEST_IN_CH) + ic;
                        accumulator += model_feature(input_addr) * model_weight(weight_addr);
                    end
                end
            end
        end

        quantized = round_nearest(accumulator);
        return (quantized < 0) ? 0 : quantized;
    endfunction

    // Track read addressing activity, overflow events, and layer_done pulses
    always @(posedge clk) begin
        if (rst) begin
            layer_done_q <= 1'b0;
        end else begin
            if (scoreboard_en) begin
                if (feature_rd_en || param_rd_en)
                    rd_events++;
                if (feature_rd_en && (feature_rd_addr % TEST_IN_CH) != 0)
                    seen_rgb_addr = 1'b1;
                if (param_rd_en && !param_is_bias && (param_local_addr >= (TEST_KERNEL * TEST_KERNEL * TEST_IN_CH)))
                    seen_ohwi_addr = 1'b1;
                if (layer_done && !layer_done_q) begin
                    done_pulses++;
                    $display("[DBG] layer_done pulse #%0d at t=%0t out_cnt=%0d",
                             done_pulses, $time, output_count);
                end
                if (layer_overflow)
                    overflow_events++;
            end
            layer_done_q <= layer_done;
        end
    end

    // Independent negedge output scoreboard
    always @(negedge clk) begin
        integer addr, y, x, oc, expected;
        if (scoreboard_en && !rst && (feature_wr_en === 1'b1)) begin
            addr = integer'(feature_wr_addr);
            if (addr >= EXPECTED_OUTPUTS) begin
                $error("[FAIL] Invalid write address %0d", addr);
                sb_fail_count++;
            end else begin
                y        = addr / (TEST_W * TEST_OUT_CH);
                x        = (addr / TEST_OUT_CH) % TEST_W;
                oc       = addr % TEST_OUT_CH;
                expected = reference_output(y, x, oc);

                if (feature_wr_data === ACT_BITS'(expected)) begin
                    sb_pass_count++;
                end else begin
                    $error("[FAIL] Address %0d [%0d,%0d,%0d]: expected %0d, got %0d",
                           addr, y, x, oc, expected, feature_wr_data);
                    sb_fail_count++;
                end

                if (oc == 0)                                     seen_ch0          = 1'b1;
                if (oc == TEST_OUT_CH-1)                         seen_ch_last      = 1'b1;
                if (y == 0 && x == 0)                            seen_tl_pad       = 1'b1;
                if (y == 16 && x == 16)                          seen_center       = 1'b1;
                if (y == 31 && x == 31)                          seen_br_pad       = 1'b1;
                if (oc == 0 && model_bias(0) < 0)                seen_bias_ch0     = 1'b1;
                if (oc == TEST_OUT_CH-1 && model_bias(oc) > 0)   seen_bias_ch_last = 1'b1;
                if (expected == 0 && feature_wr_data == 0)       seen_relu_clip    = 1'b1;

                if (seen[addr]) begin
                    $error("[FAIL] Duplicate address %0d", addr);
                    sb_fail_count++;
                end else begin
                    seen[addr] = 1'b1;
                    output_count++;
                end
            end
        end
    end

    task automatic check(input string name, input logic condition);
        if (condition) begin
            $display("[PASS] %s", name);
            pass_count++;
        end else begin
            $error("[FAIL] %s", name);
            fail_count++;
        end
    endtask

    task automatic reset_dut;
        @(negedge clk);
        scoreboard_en     = 1'b0;
        layer_done_q      = 1'b0;
        rst               = 1'b1;
        start             = 1'b0;
        layer_idx         = '0;
        seen              = '0;
        output_count      = 0;
        done_pulses       = 0;
        overflow_events   = 0;
        rd_events         = 0;
        seen_ch0          = 1'b0;
        seen_ch_last      = 1'b0;
        seen_tl_pad       = 1'b0;
        seen_center       = 1'b0;
        seen_br_pad       = 1'b0;
        seen_bias_ch0     = 1'b0;
        seen_bias_ch_last = 1'b0;
        seen_relu_clip    = 1'b0;
        seen_rgb_addr     = 1'b0;
        seen_ohwi_addr    = 1'b0;
        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;
        @(posedge clk);
        #1;
    endtask

    task automatic start_layer(input integer index);
        @(negedge clk);
        layer_idx = LAYER_IDX_BITS'(index);
        start     = 1'b1;
        @(posedge clk);
        @(negedge clk);
        start     = 1'b0;
    endtask

    integer cycle_count;
    integer plusarg_ret;
    cnn_layer_cfg_t cfg_l0;

    initial begin
        plusarg_ret = $value$plusargs("TIMEOUT=%d", max_cycles);
        plusarg_ret = $value$plusargs("STOP_CYC=%d", stop_cyc);

        rst           = 1'b0;
        start         = 1'b0;
        layer_idx     = '0;
        seen          = '0;
        output_count  = 0;
        scoreboard_en = 1'b0;

        $display("\n================================");
        $display("CNN CONV ENGINE UNIT TEST (CONV-01..CONV-15, TIMEOUT=%0d)", max_cycles);
        $display("================================");

        // CONV-01: Reset
        reset_dut();
        check("CONV-01 Reset clears busy",        !busy);
        check("CONV-01 Reset clears layer_error", !layer_error);
        check("CONV-01 Reset clears layer_done",  !layer_done);

        // CONV-02: Layer 0 configuration
        cfg_l0 = get_layer_cfg(TEST_LAYER);
        check("CONV-02 Layer 0 config",
              (cfg_l0.in_h == TEST_H) &&
              (cfg_l0.in_w == TEST_W) &&
              (cfg_l0.in_ch == TEST_IN_CH) &&
              (cfg_l0.out_ch == TEST_OUT_CH) &&
              (cfg_l0.kernel_h == TEST_KERNEL) &&
              (cfg_l0.padding == 1));

        $display("[DBG] pkg L0 type=%0d in_h=%0d out_ch=%0d",
                 cfg_l0.layer_type, cfg_l0.in_h, cfg_l0.out_ch);

        scoreboard_en = 1'b1;
        start_layer(TEST_LAYER);
        #1;
        $display("[DBG] after start_layer: busy=%b err=%b feat_rd=%b param_rd=%b",
                 busy, layer_error, feature_rd_en, param_rd_en);
        check("CONV-02 Layer 0 starts", busy || !layer_error);

        cycle_count = 0;
        while (!layer_done && cycle_count < max_cycles) begin
            @(posedge clk);
            #1;
            cycle_count++;
            if ((stop_cyc > 0) && (cycle_count >= stop_cyc)) begin
                $display("[DBG] early stop at cyc=%0d state=%0d busy=%b err=%b param_req=%b feat_req=%b tap=%0d",
                         cycle_count, dut.state, busy, layer_error,
                         dut.param_req_sent, dut.feat_req_sent, dut.tap_count);
                $finish;
            end
            if ((cycle_count % 250000) == 0)
                $display("[DBG] cyc=%0d busy=%b wr_en=%b rd_ev=%0d out_cnt=%0d",
                         cycle_count, busy, feature_wr_en, rd_events, output_count);
        end
        $display("[DBG] exited loop: layer_done=%b busy=%b err=%b rd_ev=%0d cyc=%0d out_cnt=%0d done_pulses=%0d",
                 layer_done, busy, layer_error, rd_events, cycle_count, output_count, done_pulses);

        // Allow one extra cycle to verify layer_done returns to 0 and does not re-pulse
        @(posedge clk);
        #1;
        scoreboard_en = 1'b0;

        // CONV-13 & CONV-15
        check("CONV-13 Single completion pulse", (done_pulses == 1) && !layer_done);
        check("CONV-15 Overflow reporting clean", (overflow_events == 0) && !layer_overflow);
        check("CONV-01/13 No layer_error", !layer_error);

        // CONV-03..CONV-12 coverage checks
        check("CONV-03 RGB input addressing exercised",   seen_rgb_addr);
        check("CONV-04 OHWI weight indexing exercised",  seen_ohwi_addr);
        check("CONV-05 First output channel verified",   seen_ch0);
        check("CONV-06 Last output channel verified",    seen_ch_last);
        check("CONV-07 Top-left padding exercised",      seen_tl_pad);
        check("CONV-08 Center pixel verified",           seen_center);
        check("CONV-09 Bottom-right padding exercised",  seen_br_pad);
        check("CONV-10 Per-channel bias exercised",      seen_bias_ch0 && seen_bias_ch_last);
        check("CONV-11 ReLU zero-clipping verified",     seen_relu_clip);
        check("CONV-12 16,384 unique output addresses",  (output_count == EXPECTED_OUTPUTS) && (&seen));

        // CONV-14: Invalid classifier selection
        repeat (3) @(posedge clk);
        start_layer(`CNN_NUM_LAYERS - 1);

        cycle_count = 0;
        while (!layer_error && cycle_count < 20) begin
            @(posedge clk);
            #1;
            cycle_count++;
        end
        check("CONV-14 Classifier rejected with layer_error", layer_error);

        pass_count += sb_pass_count;
        fail_count += sb_fail_count;

        $display("\n================================");
        $display("CONV ENGINE SUMMARY: PASS=%0d (sb=%0d) FAIL=%0d (sb=%0d)",
                 pass_count, sb_pass_count, fail_count, sb_fail_count);
        $display("OUTPUTS: %0d / %0d | RD_EV: %0d | CYCLES: %0d",
                 output_count, EXPECTED_OUTPUTS, rd_events, cycle_count);
        $display("================================");

        if (fail_count != 0)
            $fatal(1, "CNN convolution verification FAILED");
        if (output_count != EXPECTED_OUTPUTS)
            $fatal(1, "Incomplete convolution output coverage");

        $display("[SUCCESS] CNN CONV ENGINE VERIFICATION PASSED");
        $finish;
    end

endmodule
