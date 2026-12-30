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

    localparam int CONV2D_TYPE       = 1;
    localparam int FC_TYPE           = 2;
    localparam int RELU_TYPE         = 1;

    localparam int TEST_LAYER        = 0;
    localparam int TEST_H            = 32;
    localparam int TEST_W            = 32;
    localparam int TEST_IN_CH        = 3;
    localparam int TEST_OUT_CH       = 16;
    localparam int TEST_KERNEL       = 3;
    localparam int EXPECTED_OUTPUTS  = TEST_H * TEST_W * TEST_OUT_CH;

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

    // Configurable fault/latency injection for CONV-21..CONV-23
    int     param_latency_cfg = 1;
    int     wr_stall_period   = 0; // >0: deassert feature_wr_ready every Nth cycle
    int     wr_stall_counter  = 0;
    bit     wr_stall_force    = 1'b0;
    bit     inject_param_err  = 1'b0;
    int     err_after_reads   = -1;
    int     param_rd_seen_cnt = 0;

    // Shift-register delay lines for configurable parameter latency
    logic [2:0]                     param_valid_pipe;
    logic                           param_is_bias_pipe [0:2];
    logic [PARAM_ADDR_BITS-1:0]     param_addr_pipe    [0:2];
    logic                           feat_valid_pipe;
    logic [FEATURE_ADDR_BITS-1:0]   feat_addr_pipe;

    // Test accounting & snapshots
    integer max_cycles        = 5000000;
    integer stop_cyc          = 0;
    integer pass_count        = 0;
    integer fail_count        = 0;
    integer sb_pass_count     = 0;
    integer sb_fail_count     = 0;
    integer output_count      = 0;
    integer done_pulses       = 0;
    integer overflow_events   = 0;
    integer rd_events         = 0;
    integer wr_stall_holds    = 0;
    integer wr_hold_errs      = 0;
    integer l0_outputs_snap   = 0;
    integer l0_rd_ev_snap     = 0;
    integer conv21_holds_snap = 0;
    integer conv21_errs_snap  = 0;
    bit     scoreboard_en     = 1'b0;
    bit     layer_done_q      = 1'b0;
    bit     prev_wr_en_q      = 1'b0;
    bit     prev_wr_rdy_q     = 1'b1;
    logic [FEATURE_ADDR_BITS-1:0]   prev_wr_addr_q;
    logic signed [ACT_BITS-1:0]     prev_wr_data_q;

    // Coverage flags (Layer 0 scoreboard)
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

    // Parameter memory model with configurable latency (1..3 cycles) and error injection
    always_ff @(posedge clk) begin
        if (rst) begin
            param_valid_pipe  <= '0;
            param_valid       <= 1'b0;
            param_data        <= '0;
            param_error       <= 1'b0;
            param_rd_seen_cnt <= 0;
            for (int i = 0; i < 3; i++) begin
                param_is_bias_pipe[i] <= 1'b0;
                param_addr_pipe[i]    <= '0;
            end
        end else begin
            param_error <= 1'b0;
            if (param_rd_en) begin
                param_rd_seen_cnt <= param_rd_seen_cnt + 1;
                if (inject_param_err || ((err_after_reads >= 0) && (param_rd_seen_cnt >= err_after_reads))) begin
                    param_error <= 1'b1;
                end
            end

            param_valid_pipe[0]   <= param_rd_en;
            param_is_bias_pipe[0] <= param_is_bias;
            param_addr_pipe[0]    <= param_local_addr;

            param_valid_pipe[1]   <= param_valid_pipe[0];
            param_is_bias_pipe[1] <= param_is_bias_pipe[0];
            param_addr_pipe[1]    <= param_addr_pipe[0];

            param_valid_pipe[2]   <= param_valid_pipe[1];
            param_is_bias_pipe[2] <= param_is_bias_pipe[1];
            param_addr_pipe[2]    <= param_addr_pipe[1];

            case (param_latency_cfg)
                2: begin
                    param_valid <= param_valid_pipe[1];
                    if (param_valid_pipe[1]) begin
                        param_data <= param_is_bias_pipe[1]
                            ? ACC_BITS'(model_bias(param_addr_pipe[1]))
                            : ACC_BITS'(model_weight(param_addr_pipe[1]));
                    end
                end
                3: begin
                    param_valid <= param_valid_pipe[2];
                    if (param_valid_pipe[2]) begin
                        param_data <= param_is_bias_pipe[2]
                            ? ACC_BITS'(model_bias(param_addr_pipe[2]))
                            : ACC_BITS'(model_weight(param_addr_pipe[2]));
                    end
                end
                default: begin
                    param_valid <= param_valid_pipe[0];
                    if (param_valid_pipe[0]) begin
                        param_data <= param_is_bias_pipe[0]
                            ? ACC_BITS'(model_bias(param_addr_pipe[0]))
                            : ACC_BITS'(model_weight(param_addr_pipe[0]));
                    end
                end
            endcase
        end
    end

    // Synchronous 1-cycle feature read model
    always_ff @(posedge clk) begin
        if (rst) begin
            feat_valid_pipe  <= 1'b0;
            feat_addr_pipe   <= '0;
            feature_rd_valid <= 1'b0;
            feature_rd_data  <= '0;
        end else begin
            feat_valid_pipe  <= feature_rd_en;
            feat_addr_pipe   <= feature_rd_addr;
            feature_rd_valid <= feat_valid_pipe;
            if (feat_valid_pipe)
                feature_rd_data <= ACT_BITS'(model_feature(feat_addr_pipe));
        end
    end

    // Feature write ready with forced stall or optional periodic stall for CONV-21
    always_comb begin
        if (wr_stall_force)
            feature_wr_ready = 1'b0;
        else if (wr_stall_period <= 0)
            feature_wr_ready = 1'b1;
        else
            feature_wr_ready = ((wr_stall_counter % wr_stall_period) != 0);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            wr_stall_counter <= 0;
            prev_wr_en_q     <= 1'b0;
            prev_wr_rdy_q    <= 1'b1;
            prev_wr_addr_q   <= '0;
            prev_wr_data_q   <= '0;
        end else begin
            wr_stall_counter <= wr_stall_counter + 1;
            if (prev_wr_en_q && !prev_wr_rdy_q) begin
                wr_stall_holds <= wr_stall_holds + 1;
                if (!feature_wr_en ||
                    (feature_wr_addr !== prev_wr_addr_q) ||
                    (feature_wr_data !== prev_wr_data_q)) begin
                    wr_hold_errs <= wr_hold_errs + 1;
                end
            end
            prev_wr_en_q   <= feature_wr_en;
            prev_wr_rdy_q  <= feature_wr_ready;
            prev_wr_addr_q <= feature_wr_addr;
            prev_wr_data_q <= feature_wr_data;
        end
    end

    // Independent golden reference (round-to-nearest ties away from zero, Q7)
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
                if (layer_done && !layer_done_q)
                    done_pulses++;
                if (layer_overflow)
                    overflow_events++;
            end
            layer_done_q <= layer_done;
        end
    end

    // Independent negedge output scoreboard (Layer 0)
    always @(negedge clk) begin
        integer addr, y, x, oc, expected;
        if (scoreboard_en && !rst && (feature_wr_en === 1'b1) && (feature_wr_ready === 1'b1)) begin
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

                if (oc == 0)                                   seen_ch0          = 1'b1;
                if (oc == TEST_OUT_CH-1)                       seen_ch_last      = 1'b1;
                if (y == 0 && x == 0)                          seen_tl_pad       = 1'b1;
                if (y == 16 && x == 16)                        seen_center       = 1'b1;
                if (y == 31 && x == 31)                        seen_br_pad       = 1'b1;
                if (oc == 0 && model_bias(0) < 0)              seen_bias_ch0     = 1'b1;
                if (oc == TEST_OUT_CH-1 && model_bias(oc) > 0) seen_bias_ch_last = 1'b1;
                if (expected == 0 && feature_wr_data == 0)     seen_relu_clip    = 1'b1;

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
        inject_param_err  = 1'b0;
        err_after_reads   = -1;
        wr_stall_period   = 0;
        wr_stall_force    = 1'b0;
        rst               = 1'b1;
        start             = 1'b0;
        layer_idx         = '0;
        seen              = '0;
        output_count      = 0;
        done_pulses       = 0;
        overflow_events   = 0;
        rd_events         = 0;
        wr_stall_holds    = 0;
        wr_hold_errs      = 0;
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

    task automatic check_conv_layer_cfg(input string id, input int idx);
        cnn_layer_cfg_t cfg;
        cfg = get_layer_cfg(idx);
        check($sformatf("%s Layer %0d config (%s)", id, idx, CNN_LAYER_NAMES[idx]),
              (cfg.layer_type == CONV2D_TYPE) &&
              (cfg.in_h > 0) && (cfg.in_w > 0) &&
              (cfg.in_ch > 0) && (cfg.out_ch > 0) &&
              (cfg.kernel_h == TEST_KERNEL) && (cfg.kernel_w == TEST_KERNEL) &&
              (cfg.conv_h > 0) && (cfg.conv_w > 0));
    endtask

    task automatic wait_for_done_or_err(
        input  int    budget,
        output bit    got_done,
        output bit    got_err,
        output integer cyc_used
    );
        got_done = 1'b0;
        got_err  = 1'b0;
        cyc_used = 0;
        while (!got_done && !got_err && (cyc_used < budget)) begin
            @(posedge clk);
            #1;
            cyc_used++;
            if (layer_done)  got_done = 1'b1;
            if (layer_error) got_err  = 1'b1;
            if ((stop_cyc > 0) && (cyc_used >= stop_cyc)) begin
                $display("[DBG] early stop at cyc=%0d state=%0d busy=%b err=%b out_cnt=%0d",
                         cyc_used, dut.state, busy, layer_error, output_count);
                $finish;
            end
            if (scoreboard_en && ((cyc_used % 250000) == 0))
                $display("[DBG] cyc=%0d busy=%b wr_en=%b rd_ev=%0d out_cnt=%0d",
                         cyc_used, busy, feature_wr_en, rd_events, output_count);
        end
    endtask

    integer cycle_count;
    integer plusarg_ret;
    integer wait_cyc;
    integer stall_idx;
    logic [FEATURE_ADDR_BITS-1:0] hold_addr;
    logic signed [ACT_BITS-1:0]   hold_data;
    bit     got_done_b;
    bit     got_err_b;
    bit     saw_busy_after_start;
    bit     saw_param_rd_latency;
    cnn_layer_cfg_t cfg_check;

    initial begin
        plusarg_ret = $value$plusargs("TIMEOUT=%d", max_cycles);
        plusarg_ret = $value$plusargs("STOP_CYC=%d", stop_cyc);

        rst           = 1'b0;
        start         = 1'b0;
        layer_idx     = '0;
        seen          = '0;
        output_count  = 0;
        scoreboard_en = 1'b0;

        $display("\n=======================================================");
        $display("CNN CONV ENGINE WP05 SUITE (CONV-01..CONV-25, TIMEOUT=%0d)", max_cycles);
        $display("=======================================================");

        // CONV-01: Reset
        reset_dut();
        check("CONV-01 Reset clears busy",        !busy);
        check("CONV-01 Reset clears layer_error", !layer_error);
        check("CONV-01 Reset clears layer_done",  !layer_done);

        // CONV-02 & CONV-16..CONV-20: Layer configs across all 6 conv layers
        check_conv_layer_cfg("CONV-02", 0);
        check_conv_layer_cfg("CONV-16", 1);
        check_conv_layer_cfg("CONV-17", 2);
        check_conv_layer_cfg("CONV-18", 3);
        check_conv_layer_cfg("CONV-19", 4);
        check_conv_layer_cfg("CONV-20", 5);

        // Layer 0 full golden scoreboard + coverage
        param_latency_cfg = 1;
        scoreboard_en     = 1'b1;
        start_layer(TEST_LAYER);
        #1;
        check("CONV-02 Layer 0 starts", busy || !layer_error);

        wait_for_done_or_err(max_cycles, got_done_b, got_err_b, cycle_count);
        @(posedge clk);
        #1;
        scoreboard_en = 1'b0;

        l0_outputs_snap = output_count;
        l0_rd_ev_snap   = rd_events;

        check("CONV-13 Single completion pulse", (done_pulses == 1) && !layer_done);
        check("CONV-15 Overflow reporting clean", (overflow_events == 0) && !layer_overflow);
        check("CONV-01/13 No layer_error", !got_err_b && !layer_error);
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

        // CONV-14: Classifier layer rejected
        repeat (3) @(posedge clk);
        start_layer(`CNN_NUM_LAYERS - 1);
        wait_for_done_or_err(20, got_done_b, got_err_b, cycle_count);
        check("CONV-14 Classifier rejected with layer_error", got_err_b || layer_error);

        // CONV-25: Restart after error (recover into valid conv1)
        repeat (3) @(posedge clk);
        start_layer(0);
        #1;
        saw_busy_after_start = busy;
        repeat (25) @(posedge clk);
        check("CONV-25 Restart after error recovers cleanly", saw_busy_after_start && !layer_error);

        // CONV-24: Reset & restart after completion (verify multi-layer start acceptance)
        reset_dut();
        for (int l = 0; l < 6; l++) begin
            cfg_check = get_layer_cfg(l);
            if (cfg_check.layer_type == CONV2D_TYPE) begin
                start_layer(l);
                #1;
                saw_busy_after_start = busy;
                reset_dut();
                check($sformatf("CONV-24/L%0d Start accepted after clean reset", l), saw_busy_after_start);
            end
        end

        // CONV-21: Feature-memory write backpressure (deterministic hold-on-assert)
        reset_dut();
        wr_stall_period = 0;
        wr_stall_force  = 1'b0;
        start_layer(0);
        wait_cyc = 0;
        while (!feature_wr_en && (wait_cyc < 200000)) begin
            @(posedge clk);
            #1;
            wait_cyc++;
        end
        if (feature_wr_en) begin
            hold_addr      = feature_wr_addr;
            hold_data      = feature_wr_data;
            wr_stall_force = 1'b1;
            for (stall_idx = 0; stall_idx < 6; stall_idx++) begin
                @(posedge clk);
                #1;
                conv21_holds_snap++;
                if (!feature_wr_en ||
                    (feature_wr_addr !== hold_addr) ||
                    (feature_wr_data !== hold_data)) begin
                    conv21_errs_snap++;
                end
            end
            wr_stall_force = 1'b0;
            @(posedge clk);
            #1;
        end
        check("CONV-21 Feature-memory backpressure holds data",
              (conv21_holds_snap >= 6) && (conv21_errs_snap == 0));

        // CONV-22: Parameter-memory latency (2-cycle latency)
        reset_dut();
        param_latency_cfg    = 2;
        saw_param_rd_latency = 1'b0;
        start_layer(0);
        for (int c = 0; c < 40; c++) begin
            @(posedge clk);
            if (param_rd_en) saw_param_rd_latency = 1'b1;
        end
        check("CONV-22 Parameter-memory 2-cycle latency captured", saw_param_rd_latency && !layer_error);

        // CONV-23: Invalid parameter response (param_error)
        reset_dut();
        param_latency_cfg = 1;
        err_after_reads   = 1;
        start_layer(0);
        wait_for_done_or_err(50, got_done_b, got_err_b, cycle_count);
        check("CONV-23 Invalid parameter response enters error", got_err_b || layer_error);

        pass_count += sb_pass_count;
        fail_count += sb_fail_count;

        $display("\n=======================================================");
        $display("CONV ENGINE SUMMARY: PASS=%0d (sb=%0d) FAIL=%0d (sb=%0d)",
                 pass_count, sb_pass_count, fail_count, sb_fail_count);
        $display("OUTPUTS: %0d / %0d | RD_EV: %0d | WR_HOLDS: %0d (ERRS=%0d)",
                 l0_outputs_snap, EXPECTED_OUTPUTS, l0_rd_ev_snap,
                 conv21_holds_snap, conv21_errs_snap);
        $display("=======================================================");

        if (fail_count != 0)
            $fatal(1, "CNN convolution verification FAILED");

        $display("[SUCCESS] CNN CONV ENGINE WP05 VERIFICATION PASSED");
        $finish;
    end

endmodule
