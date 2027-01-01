`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_argmax;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned SCORE_BITS  = `CNN_ACC_BITS;
    localparam int unsigned NUM_CLASSES = `CNN_NUM_CLASSES;
    localparam int unsigned IDX_BITS    = (NUM_CLASSES > 1) ? $clog2(NUM_CLASSES) : 1;

    localparam logic signed [SCORE_BITS-1:0] INT32_MAX = 32'sh7FFF_FFFF;
    localparam logic signed [SCORE_BITS-1:0] INT32_MIN = -32'sh8000_0000;

    logic clk = 0;
    logic rst;

    logic                              start;
    logic                              scores_valid;
    logic signed [SCORE_BITS-1:0]      scores [0:NUM_CLASSES-1];

    logic                              busy;
    logic                              done;
    logic                              valid;
    logic                              error;

    logic [IDX_BITS-1:0]               predicted_class;
    logic signed [SCORE_BITS-1:0]      max_score;

    int done_pulses = 0;
    int err_pulses  = 0;
    int pass_count  = 0;
    int fail_count  = 0;

    cnn_argmax #(
        .SCORE_BITS  (SCORE_BITS),
        .NUM_CLASSES (NUM_CLASSES),
        .IDX_BITS    (IDX_BITS)
    ) dut (
        .clk             (clk),
        .rst             (rst),
        .start           (start),
        .scores_valid    (scores_valid),
        .scores          (scores),
        .busy            (busy),
        .done            (done),
        .valid           (valid),
        .error           (error),
        .predicted_class (predicted_class),
        .max_score       (max_score)
    );

    always #5 clk = ~clk;

    always @(negedge clk) begin
        if (!rst) begin
            if (done)  done_pulses++;
            if (error) err_pulses++;
        end
    end

    task automatic check(input string name, input logic cond);
        if (cond === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", name);
        end else begin
            fail_count++;
            $error("[FAIL] %s (pred=%0d max=%0d busy=%b done=%b valid=%b err=%b)",
                     name, predicted_class, $signed(max_score), busy, done, valid, error);
        end
    endtask

    task automatic run_argmax_pass(
        input string                       label,
        input logic signed [SCORE_BITS-1:0] s0,
        input logic signed [SCORE_BITS-1:0] s1,
        input logic signed [SCORE_BITS-1:0] s2,
        input logic signed [SCORE_BITS-1:0] s3,
        input int unsigned                   exp_idx,
        input logic signed [SCORE_BITS-1:0] exp_max
    );
        int cyc = 0;
        done_pulses = 0;
        err_pulses  = 0;

        @(negedge clk);
        scores[0]    = s0;
        scores[1]    = s1;
        scores[2]    = s2;
        scores[3]    = s3;
        scores_valid = 1'b1;
        start        = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;

        while ((done_pulses == 0) && (err_pulses == 0) && (cyc < 64)) begin
            @(posedge clk);
            cyc++;
        end

        check({label, " single done pulse"}, (done_pulses == 1) && (err_pulses == 0));
        check({label, " class & score match"},
              (int'(predicted_class) == int'(exp_idx)) &&
              ($signed(max_score) == $signed(exp_max)) &&
              (valid === 1'b1) && (busy === 1'b0));
    endtask

    initial begin
        logic [IDX_BITS-1:0]          prev_class;
        logic signed [SCORE_BITS-1:0] prev_max;

        rst          = 1'b1;
        start        = 1'b0;
        scores_valid = 1'b0;
        for (int i = 0; i < int'(NUM_CLASSES); i++) scores[i] = '0;

        repeat (4) @(posedge clk);
        #1;
        // ARG11: Reset clears status and outputs
        check("ARG11 Reset clears state",
              !busy && !done && !valid && !error &&
              (predicted_class == '0) && (max_score == '0));

        @(negedge clk);
        rst = 1'b0;

        // ARG01-ARG04: Each class largest
        run_argmax_pass("ARG01_CLS0_MAX",  32'sd100,   32'sd50,    32'sd20,    32'sd10,    0, 32'sd100);
        run_argmax_pass("ARG02_CLS1_MAX",  32'sd10,    32'sd500,   32'sd20,    32'sd10,    1, 32'sd500);
        run_argmax_pass("ARG03_CLS2_MAX",  32'sd10,    32'sd20,    32'sd900,   32'sd10,    2, 32'sd900);
        run_argmax_pass("ARG04_CLS3_MAX",  32'sd10,    32'sd20,    32'sd30,    32'sd1200,  3, 32'sd1200);

        // ARG05: All negative scores
        run_argmax_pass("ARG05_ALL_NEG",  -32'sd100,  -32'sd5,    -32'sd50,   -32'sd20,   1, -32'sd5);

        // ARG06: All zero scores
        run_argmax_pass("ARG06_ALL_ZERO",  32'sd0,     32'sd0,     32'sd0,     32'sd0,     0, 32'sd0);

        // ARG07: Two equal maximum scores -> lowest index wins
        run_argmax_pass("ARG07_TIE_1_3",   32'sd10,    32'sd75,    32'sd12,    32'sd75,    1, 32'sd75);

        // ARG08: Four equal scores -> index 0
        run_argmax_pass("ARG08_TIE_ALL",   32'sd42,    32'sd42,    32'sd42,    32'sd42,    0, 32'sd42);

        // ARG09: INT32 min/max signed comparison
        run_argmax_pass("ARG09_INT32_EXT", INT32_MIN,  INT32_MAX,  32'sd0,     -32'sd1,    1, INT32_MAX);

        // ARG10: Negative maximum vs positive minimum
        run_argmax_pass("ARG10_NEG_VS_POS",-32'sd1,    -32'sd100,  -32'sd50,   32'sd1,     3, 32'sd1);

        // ARG15: Output stability across idle cycles (ARG14 continuity check)
        prev_class = predicted_class;
        prev_max   = max_score;
        repeat (10) @(posedge clk);
        check("ARG15 Result remains stable",
              (predicted_class == prev_class) && (max_score == prev_max) && (valid === 1'b1));

        // ARG12: Start while busy / invalid scores_valid error handling
        done_pulses = 0;
        err_pulses  = 0;
        @(negedge clk);
        scores_valid = 1'b0;
        start        = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;
        repeat (3) @(posedge clk);
        check("ARG12/ARG09 Invalid scores_valid pulses error", (err_pulses == 1) && (done_pulses == 0));

        // ARG11b: Reset mid-comparison
        @(negedge clk);
        scores[0] = -32'sd10; scores[1] = 32'sd50; scores[2] = 32'sd10; scores[3] = 32'sd0;
        scores_valid = 1'b1;
        start        = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;
        @(posedge clk);
        @(negedge clk);
        rst = 1'b1;
        @(posedge clk);
        #1;
        check("ARG11b Mid-run reset clears busy/valid", !busy && !valid && !done && !error);
        @(negedge clk);
        rst = 1'b0;

        // ARG14: Consecutive independent classification after recovery
        run_argmax_pass("ARG14_POST_RST",  32'sd5,     32'sd6,     32'sd99,    32'sd7,     2, 32'sd99);

        $display("\n======================================");
        $display("ARGMAX TB SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "ARGMAX TB FAILED");

        $finish;
    end

endmodule
