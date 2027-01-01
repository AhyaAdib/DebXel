`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_multilayer_controller;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned ACT_BITS          = `CNN_ACT_BITS;
    localparam int unsigned ACC_BITS          = `CNN_ACC_BITS;
    localparam int unsigned LAYER_BITS        = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;
    localparam int unsigned FEATURE_ADDR_BITS = 16;
    localparam int unsigned PARAM_ADDR_BITS   = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1;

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

    logic signed [ACT_BITS-1:0]   neg_50;
    logic signed [ACT_BITS-1:0]   preload_val;

    int pass_count = 0;
    int fail_count = 0;
    int done_pulses = 0;
    int classifier_ready_pulses = 0;

    int unsigned buf_depth;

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

    always @(posedge clk) begin
        if (!rst) begin
            if (sequence_done)    done_pulses++;
            if (classifier_ready) classifier_ready_pulses++;
        end
    end

    function automatic int find_first_layer_type(input int unsigned target_type);
        for (int i = 0; i < int'(CNN_LAYER_COUNT); i++) begin
            if (CNN_LAYERS[i].layer_type == target_type)
                return i;
        end
        return -1;
    endfunction

    task automatic check_hex_file(input string path, input string label);
        int fd = $fopen(path, "r");
        if (fd == 0) begin
            fail_count++;
            $error("[FAIL] Missing %s hex file: %s", label, path);
        end else begin
            $fclose(fd);
            pass_count++;
            $display("[PASS] Found %s hex file: %s", label, path);
        end
    endtask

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

    task automatic preload(
        input logic [FEATURE_ADDR_BITS-1:0] addr,
        input logic signed [ACT_BITS-1:0]   data
    );
        @(negedge clk);
        input_load_en   = 1'b1;
        input_load_addr = addr;
        input_load_data = data;
        #1;
        if (!input_load_ready)
            $fatal(1, "Preload unexpectedly not ready at addr=%0d", addr);
        @(posedge clk);
        #1;
        input_load_en   = 1'b0;
    endtask

    localparam int CLASSIFIER_IDX = find_first_layer_type(2);

    initial begin
        buf_depth   = dut.u_feature_buffer.DEPTH;
        neg_50      = -signed'(ACT_BITS'('d50));
        preload_val =  signed'(ACT_BITS'('d99));

        $display("\n======================================");
        $display("CNN MULTILAYER CONTROLLER TEST (DEPTH=%0d, CLASSIFIER=%0d)",
                 buf_depth, CLASSIFIER_IDX);
        $display("======================================");

        check_hex_file({HEX_BASE, "/cnn_weights.hex"}, "weights");
        check_hex_file({HEX_BASE, "/cnn_biases.hex"},  "biases");

        rst             = 1'b1;
        start           = 1'b0;
        start_layer_idx = '0;
        input_load_en   = 1'b0;
        input_load_addr = '0;
        input_load_data = '0;

        repeat (3) @(posedge clk);
        #1;

        // MC01: Reset state
        check("MC01 Busy cleared",             !busy);
        check("MC01 Sequence done cleared",    !sequence_done);
        check("MC01 Classifier ready cleared", !classifier_ready);
        check("MC01 Layer error cleared",      !layer_error);
        check("MC01 Memory error cleared",     !mem_error);
        check("MC01 Overflow cleared",         !layer_overflow);

        @(negedge clk);
        rst = 1'b0;

        // MC02: Preload ready while idle
        #1;
        check("MC02 Input preload ready", input_load_ready);
        check("MC02 Idle buffer_wr_en=0", dut.buffer_wr_en === 1'b0);

        // MC03: First input write into Bank A
        preload(FEATURE_ADDR_BITS'(0), signed'(ACT_BITS'('d25)));
        check("MC03 First input stored",
              dut.u_feature_buffer.bank_a[0] === signed'(ACT_BITS'('d25)));

        // MC04: Consecutive input writes
        preload(FEATURE_ADDR_BITS'(1), signed'(ACT_BITS'('d50)));
        preload(FEATURE_ADDR_BITS'(2), signed'(ACT_BITS'('d75)));
        preload(FEATURE_ADDR_BITS'(3), signed'(ACT_BITS'('d100)));
        check("MC04 Address 1 stored", dut.u_feature_buffer.bank_a[1] === signed'(ACT_BITS'('d50)));
        check("MC04 Address 2 stored", dut.u_feature_buffer.bank_a[2] === signed'(ACT_BITS'('d75)));
        check("MC04 Address 3 stored", dut.u_feature_buffer.bank_a[3] === signed'(ACT_BITS'('d100)));

        // MC05: Signed negative activation preserved
        preload(FEATURE_ADDR_BITS'(4), neg_50);
        check("MC05 Negative activation preserved",
              dut.u_feature_buffer.bank_a[4] === neg_50);

        // MC06: Last valid memory address (DEPTH - 1)
        preload(FEATURE_ADDR_BITS'(buf_depth - 1), signed'(ACT_BITS'('d100)));
        check("MC06 Last valid address stored",
              dut.u_feature_buffer.bank_a[buf_depth - 1] === signed'(ACT_BITS'('d100)));

        // MC07: Invalid preload address rejected without false mem_error
        @(negedge clk);
        input_load_en   = 1'b1;
        input_load_addr = FEATURE_ADDR_BITS'(buf_depth);
        input_load_data = signed'(ACT_BITS'('d10));
        #1;
        check("MC07 Invalid preload not ready", !input_load_ready);
        @(posedge clk);
        #1;
        check("MC07 No mem_error on rejected preload", !mem_error);
        @(negedge clk);
        input_load_en = 1'b0;

        // MC08..MC11: Classifier request blocks preload, pulses error, recovers to idle
        if (CLASSIFIER_IDX >= 0) begin
            done_pulses = 0;
            @(negedge clk);
            start           = 1'b1;
            start_layer_idx = LAYER_BITS'(CLASSIFIER_IDX);
            input_load_en   = 1'b1;
            input_load_addr = FEATURE_ADDR_BITS'(10);
            input_load_data = preload_val;
            #1;
            check("MC08 Preload blocked during start", !input_load_ready);
            @(posedge clk);
            #1;
            start         = 1'b0;
            input_load_en = 1'b0;

            @(posedge clk);
            #1;
            check("MC09 Classifier rejected (not busy)", !busy);
            check("MC10 Layer error asserted",          layer_error);
            check("MC10 Sequence done asserted",        sequence_done);

            @(posedge clk);
            #1;
            check("MC11 Controller returns idle",       !busy);
            check("MC11 Error pulse cleared",           !layer_error);
            check("MC11 Single sequence_done pulse",    done_pulses == 1);
        end else begin
            check("MC09 Classifier layer exists in pkg", 1'b0);
        end

        // MC12: Reset after operation
        @(negedge clk);
        rst = 1'b1;
        @(posedge clk);
        #1;
        check("MC12 Reset clears busy",             !busy);
        check("MC12 Reset clears completion",       !sequence_done);
        check("MC12 Reset clears classifier_ready", !classifier_ready);
        check("MC12 Reset clears layer_error",      !layer_error);

        @(negedge clk);
        rst = 1'b0;

        // MC13 & MC14: Clean overflow and memory error flags
        #1;
        check("MC13 No false overflow",     !layer_overflow);
        check("MC14 No false memory error", !mem_error);

        $display("\n======================================");
        $display("MULTILAYER CONTROLLER SUMMARY: PASS=%0d FAIL=%0d (cls_rdy_pulses=%0d)",
                 pass_count, fail_count, classifier_ready_pulses);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "MULTILAYER CONTROLLER TEST FAILED");

        $finish;
    end

    initial begin
        #100000;
        $fatal(1, "MULTILAYER CONTROLLER TEST TIMEOUT");
    end

endmodule
