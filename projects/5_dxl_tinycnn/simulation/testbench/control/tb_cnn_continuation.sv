`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_continuation;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned ACT_BITS          = `CNN_ACT_BITS;
    localparam int unsigned ACC_BITS          = `CNN_ACC_BITS;
    localparam int unsigned LAYER_BITS        = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;
    localparam int unsigned FEATURE_ADDR_BITS = 16;
    localparam int unsigned PARAM_ADDR_BITS   = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1;

    localparam longint unsigned MAX_SEQ_CYCLES = 64'd40_000_000;
    localparam longint unsigned HB_INTERVAL    = 64'd2_000_000;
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
    int classifier_ready_pulses = 0;
    int pool_done_pulses = 0;
    longint unsigned boundary_wait_cycles = 0;
    longint unsigned pool_busy_cycles = 0;
    longint unsigned buf_wr_cycles = 0;
    int layer_enter_count[0:31];

    logic [LAYER_BITS-1:0] prev_layer_idx;
    logic                  prev_busy;
    logic                  prev_pool_busy;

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
            if (sequence_done)         done_pulses++;
            if (classifier_ready)      classifier_ready_pulses++;
            if (dut.pool_done)         pool_done_pulses++;
            if (boundary_wait && busy) boundary_wait_cycles++;
            if (dut.pool_busy)         pool_busy_cycles++;
            if (dut.buffer_wr_en)      buf_wr_cycles++;

            // Count distinct layer activations (ignore intra-layer pool_busy toggles)
            if (busy && (!prev_busy || ((active_layer_idx !== prev_layer_idx) && !dut.pool_busy && !prev_pool_busy))) begin
                if (int'(active_layer_idx) < 32)
                    layer_enter_count[int'(active_layer_idx)]++;
                $display("[TRACE] t=%0t enter layer=%0d ctrl=%0d sched=%0d src=%0d dst=%0d bwait=%b pool_busy=%b",
                         $time, active_layer_idx, dut.ctrl_state,
                         dut.u_layer_scheduler.state,
                         dut.u_layer_scheduler.src_bank,
                         dut.u_layer_scheduler.dst_bank,
                         boundary_wait, dut.pool_busy);
            end

            if (dut.pool_busy && !prev_pool_busy) begin
                $display("[POOL] t=%0t start layer=%0d ctrl=%0d src=%0d dst=%0d bwait=%b",
                         $time, active_layer_idx, dut.ctrl_state,
                         dut.u_layer_scheduler.src_bank,
                         dut.u_layer_scheduler.dst_bank,
                         boundary_wait);
            end

            prev_busy      <= busy;
            prev_layer_idx <= active_layer_idx;
            prev_pool_busy <= dut.pool_busy;
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            prev_busy      <= 1'b0;
            prev_layer_idx <= '0;
            prev_pool_busy <= 1'b0;
        end
    end

    task automatic check(input string name, input logic condition);
        if (condition === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", name);
        end else begin
            fail_count++;
            $error("[FAIL] %s (busy=%b done=%b bwait=%b pool_busy=%b cls_rdy=%b err=%b mem_err=%b ovf=%b idx=%0d)",
                     name, busy, sequence_done, boundary_wait, dut.pool_busy,
                     classifier_ready, layer_error, mem_error, layer_overflow,
                     active_layer_idx);
        end
    endtask

    task automatic clear_counters();
        done_pulses             = 0;
        classifier_ready_pulses = 0;
        pool_done_pulses        = 0;
        boundary_wait_cycles    = 0;
        pool_busy_cycles        = 0;
        buf_wr_cycles           = 0;
        for (int i = 0; i < 32; i++)
            layer_enter_count[i] = 0;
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

    task automatic run_full_sequence(
        input  string           label,
        input  longint unsigned max_cycles,
        output bit              completed_ok
    );
        longint unsigned cyc = 0;
        longint unsigned next_hb = HB_INTERVAL;
        completed_ok = 1'b0;

        clear_counters();
        @(negedge clk);
        start_layer_idx = '0;
        start           = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;

        while ((done_pulses == 0) && !layer_error && (cyc < max_cycles)) begin
            @(posedge clk);
            cyc++;
            if (cyc >= next_hb) begin
                $display("[HB] %s cyc=%0d idx=%0d ctrl=%0d src=%0d dst=%0d pool_cyc=%0d bwait_cyc=%0d wr_cyc=%0d",
                         label, cyc, active_layer_idx, dut.ctrl_state,
                         dut.u_layer_scheduler.src_bank,
                         dut.u_layer_scheduler.dst_bank,
                         pool_busy_cycles, boundary_wait_cycles, buf_wr_cycles);
                next_hb += HB_INTERVAL;
            end
        end

        $display("[DONE] %s cycles=%0d done_pulses=%0d cls_rdy_pulses=%0d pool_done=%0d pool_cyc=%0d bwait_cyc=%0d err=%b ovf=%b",
                 label, cyc, done_pulses, classifier_ready_pulses,
                 pool_done_pulses, pool_busy_cycles, boundary_wait_cycles,
                 layer_error, layer_overflow);
        $display("[LAYERS] %s: L0=%0d L1=%0d L2=%0d L3=%0d L4=%0d L5=%0d",
                 label, layer_enter_count[0], layer_enter_count[1],
                 layer_enter_count[2], layer_enter_count[3],
                 layer_enter_count[4], layer_enter_count[5]);

        completed_ok = (done_pulses == 1) && (layer_error === 1'b0);
    endtask

    initial begin
        bit ok;

        rst             = 1'b1;
        start           = 1'b0;
        start_layer_idx = '0;
        input_load_en   = 1'b0;
        input_load_addr = '0;
        input_load_data = '0;
        clear_counters();

        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        preload_pattern(16);

        // D3.1 - D3.4 & D3.6 - D3.7
        run_full_sequence("D3_AUTO_SEQ", MAX_SEQ_CYCLES, ok);
        check("D3.4 Exactly one sequence_done pulse", done_pulses == 1);
        check("D3.3 Classifier ready pulsed once",     classifier_ready_pulses == 1);
        check("D3.2 Pooling execution observed",        (pool_busy_cycles > 0) && (pool_done_pulses > 0));
        if (boundary_wait_cycles == 0)
            $display("[NOTE] D3.2 boundary_wait_cycles=0 (check controller boundary_wait contract)");
        check("D3.1 Layer 0 executed once",            layer_enter_count[0] == 1);
        check("D3.1 Layer 1 executed once",            layer_enter_count[1] == 1);
        check("D3.7 No false layer_error",             !layer_error);
        check("D3.7 No false mem_error",               !mem_error);

        // D3.5: Mid-run synchronous reset recovery
        @(negedge clk);
        start_layer_idx = '0;
        start           = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;
        repeat (10) @(posedge clk);
        @(negedge clk);
        rst = 1'b1;
        @(posedge clk); // synchronous reset takes effect on posedge
        #1;
        check("D3.5 Reset clears busy and status",
              !busy && !sequence_done && !layer_error && !classifier_ready);
        @(negedge clk);
        rst = 1'b0;

        run_full_sequence("D3_POST_RESET_SEQ", MAX_SEQ_CYCLES, ok);
        check("D3.5 Post-reset single sequence_done", done_pulses == 1);
        check("D3.5 Post-reset no layer_error",      !layer_error);

        $display("\n======================================");
        $display("CONTINUATION SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "CONTINUATION TEST FAILED");

        $finish;
    end

    initial begin
        #1500000000;
        $fatal(1, "CONTINUATION TEST TIMEOUT");
    end

endmodule
