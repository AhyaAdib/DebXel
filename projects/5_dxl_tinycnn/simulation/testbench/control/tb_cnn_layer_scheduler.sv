`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_layer_scheduler;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned LAYER_BITS  =
        (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;
    localparam int unsigned CONV2D_TYPE = 1;

    logic clk = 0;
    logic rst;

    logic                      start;
    logic [LAYER_BITS-1:0]     start_layer_idx;

    logic                      conv_done;
    logic                      conv_error;

    logic                      conv_start;
    logic [LAYER_BITS-1:0]     active_layer_idx;

    logic                      src_bank;
    logic                      dst_bank;

    logic                      busy;
    logic                      sequence_done;
    logic                      boundary_wait;
    logic                      layer_error;

    int pass_count = 0;
    int fail_count = 0;

    cnn_layer_scheduler #(
        .LAYER_IDX_BITS (LAYER_BITS)
    ) dut (
        .clk              (clk),
        .rst              (rst),
        .start            (start),
        .start_layer_idx  (start_layer_idx),
        .conv_done        (conv_done),
        .conv_error       (conv_error),
        .conv_start       (conv_start),
        .active_layer_idx (active_layer_idx),
        .src_bank         (src_bank),
        .dst_bank         (dst_bank),
        .busy             (busy),
        .sequence_done    (sequence_done),
        .boundary_wait    (boundary_wait),
        .layer_error      (layer_error)
    );

    always #5 clk = ~clk;

    function automatic int find_first_layer_type(input int unsigned target_type);
        for (int i = 0; i < int'(CNN_LAYER_COUNT); i++) begin
            if (CNN_LAYERS[i].layer_type == target_type)
                return i;
        end
        return -1;
    endfunction

    task automatic check(input string name, input logic condition);
        if (condition === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", name);
        end else begin
            fail_count++;
            $error("[FAIL] %s", name);
        end
    endtask

    task automatic start_layer(input int unsigned index);
        @(negedge clk);
        start           = 1'b1;
        start_layer_idx = LAYER_BITS'(index);
        @(posedge clk);
        #1;
        start           = 1'b0;
    endtask

    task automatic wait_conv_start(input string tag);
        int timeout = 0;
        while (!conv_start && (timeout < 10)) begin
            @(posedge clk);
            #1;
            timeout++;
        end
        check($sformatf("%s conv_start observed", tag), conv_start);
    endtask

    task automatic complete_conv;
        @(negedge clk);
        conv_done = 1'b1;
        @(posedge clk);
        #1;
        conv_done = 1'b0;
    endtask

    task automatic check_transition(
        input string       tag,
        input int unsigned expected_layer,
        input logic        expected_src,
        input logic        expected_dst
    );
        check($sformatf("%s active layer index == %0d", tag, expected_layer),
              active_layer_idx == LAYER_BITS'(expected_layer));
        check($sformatf("%s src_bank == %0b", tag, expected_src),
              src_bank === expected_src);
        check($sformatf("%s dst_bank == %0b", tag, expected_dst),
              dst_bank === expected_dst);
    endtask

    localparam int CLASSIFIER_IDX = find_first_layer_type(2);
    localparam int OOB_IDX        = int'(CNN_LAYER_COUNT);

    initial begin
        $display("\n======================================");
        $display("CNN LAYER SCHEDULER TEST (LAYERS=%0d, CLASSIFIER=%0d)",
                 CNN_LAYER_COUNT, CLASSIFIER_IDX);
        $display("======================================");

        rst             = 1'b1;
        start           = 1'b0;
        start_layer_idx = '0;
        conv_done       = 1'b0;
        conv_error      = 1'b0;

        repeat (3) @(posedge clk);
        #1;

        // LS01 & LS02: Reset state and initial bank ownership
        check("LS01 Reset idle",              !busy);
        check("LS01 Reset no completion",     !sequence_done);
        check("LS02 Initial source bank A",   src_bank === 1'b0);
        check("LS02 Initial dest bank B",     dst_bank === 1'b1);

        @(negedge clk);
        rst = 1'b0;

        // LS03..LS08: conv1 -> conv2 -> pooling boundary
        start_layer(0);
        check("LS03 Conv1 accepted", busy);
        wait_conv_start("LS04");
        check("LS04 Conv1 active index", active_layer_idx == LAYER_BITS'(0));

        complete_conv();
        check_transition("LS05/LS06", 1, 1'b1, 1'b0);
        check("LS05 Still busy", busy);
        wait_conv_start("LS05");

        complete_conv();
        check("LS07 Boundary wait asserted",       boundary_wait);
        check("LS08 Sequence done at boundary",    sequence_done);
        check("LS08 Scheduler idle at boundary",   !busy);

        // LS09..LS11: Restart at conv3 -> conv4 -> pooling boundary
        start_layer(2);
        check("LS09 Conv3 accepted", busy);
        wait_conv_start("LS09");

        complete_conv();
        check_transition("LS10", 3, 1'b1, 1'b0);
        wait_conv_start("LS10");

        complete_conv();
        check("LS11 Conv4 boundary asserted", boundary_wait);
        check("LS11 Conv4 sequence done",     sequence_done);

        // LS12..LS14: Restart at conv5 -> conv6 -> final completion
        start_layer(4);
        check("LS12 Conv5 accepted", busy);
        wait_conv_start("LS12");

        complete_conv();
        check_transition("LS13", 5, 1'b1, 1'b0);
        wait_conv_start("LS13");

        complete_conv();
        check("LS14 Final sequence done",        sequence_done);
        check("LS14 Scheduler idle",             !busy);
        check("LS14 No boundary after final",    !boundary_wait);

        // LS15: Classifier layer rejected (1-cycle ST_ERROR pulse)
        if (CLASSIFIER_IDX >= 0) begin
            start_layer(CLASSIFIER_IDX);
            @(posedge clk);
            #1;
            check("LS15 Classifier rejected",        !busy);
            check("LS15 Classifier error reported",  layer_error);
            check("LS15 Error completes sequence",   sequence_done);
            @(posedge clk);
            #1;
            check("LS15 Error pulse clears",         !layer_error);
        end else begin
            check("LS15 Classifier layer exists in pkg", 1'b0);
        end

        // LS16: Out-of-range layer index rejected
        start_layer(OOB_IDX);
        @(posedge clk);
        #1;
        check("LS16 Out-of-range rejected",      !busy);
        check("LS16 Out-of-range error",         layer_error);
        @(posedge clk);
        #1;
        check("LS16 Out-of-range error clears",  !layer_error);

        // LS17 & LS18: Compute engine error & recovery
        start_layer(0);
        wait_conv_start("LS17");
        @(negedge clk);
        conv_error = 1'b1;
        @(posedge clk);
        #1;
        conv_error = 1'b0;
        @(posedge clk);
        #1;
        check("LS17 Convolution error reported", layer_error);
        check("LS17 Scheduler idle after err",   !busy);

        start_layer(0);
        check("LS18 Restart accepted", busy);
        wait_conv_start("LS18");

        // LS19: Start request while busy is ignored
        @(negedge clk);
        start           = 1'b1;
        start_layer_idx = LAYER_BITS'(2);
        @(posedge clk);
        #1;
        start           = 1'b0;
        check("LS19 Original layer stays active", active_layer_idx == LAYER_BITS'(0));

        // LS20: Completion pulse width (1 cycle)
        complete_conv();
        wait_conv_start("LS20");
        complete_conv();
        check("LS20 Completion pulse asserted",  sequence_done);
        @(posedge clk);
        #1;
        check("LS20 Completion pulse 1 cycle",   !sequence_done);

        $display("\n======================================");
        $display("SCHEDULER SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "SCHEDULER TEST FAILED");

        $finish;
    end

    initial begin
        #100000;
        $fatal(1, "SCHEDULER TEST TIMEOUT");
    end

endmodule
