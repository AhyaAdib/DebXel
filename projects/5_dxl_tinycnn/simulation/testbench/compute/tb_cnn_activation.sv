`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_activation;
    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned DATA_BITS = `CNN_ACT_BITS;
    localparam logic [1:0]  ACT_NONE  = 2'd0;
    localparam logic [1:0]  ACT_RELU  = 2'd1;
    localparam logic [1:0]  ACT_BAD   = 2'd3;

    logic                        clk;
    logic                        rst;
    logic                        in_valid;
    logic                        in_ready;
    logic signed [DATA_BITS-1:0] in_data;
    logic [1:0]                  activation_type;
    logic                        out_valid;
    logic                        out_ready;
    logic signed [DATA_BITS-1:0] out_data;
    logic                        error;

    logic signed [DATA_BITS-1:0] held_data;
    logic signed [DATA_BITS-1:0] prev_out_data;
    logic                        prev_out_valid;
    logic signed [DATA_BITS-1:0] exp_neg25;
    logic signed [DATA_BITS-1:0] exp_pos18;
    logic signed [DATA_BITS-1:0] exp_pos12;
    logic signed [DATA_BITS-1:0] exp_pos77;
    logic signed [DATA_BITS-1:0] exp_pos5;

    int err_cnt = 0;

    cnn_activation #(
        .DATA_BITS(DATA_BITS)
    ) dut (
        .clk             (clk),
        .rst             (rst),
        .in_valid        (in_valid),
        .in_ready        (in_ready),
        .in_data         (in_data),
        .activation_type (activation_type),
        .out_valid       (out_valid),
        .out_ready       (out_ready),
        .out_data        (out_data),
        .error           (error)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    task automatic check_cond(input bit cond, input string msg);
        if (!cond) begin
            $display("[FAIL] t=%0t %s (act_t=%0d in_v=%b in_r=%b in_d=%0d out_v=%b out_r=%b out_d=%0d err=%b)",
                     $time, msg, activation_type, in_valid, in_ready, in_data,
                     out_valid, out_ready, out_data, error);
            err_cnt++;
        end
    endtask

    task automatic drive_beat(
        input logic [1:0]                  act_mode,
        input logic signed [DATA_BITS-1:0] data_val,
        input logic                        ready_val
    );
        @(negedge clk);
        activation_type = act_mode;
        in_data         = data_val;
        out_ready       = ready_val;
        in_valid        = 1'b1;
        @(posedge clk);
        #1; // settle after NBA
        in_valid        = 1'b0;
    endtask

    initial begin
        exp_neg25 = -signed'(DATA_BITS'('d25));
        exp_pos18 =  signed'(DATA_BITS'('d18));
        exp_pos12 =  signed'(DATA_BITS'('d12));
        exp_pos77 =  signed'(DATA_BITS'('d77));
        exp_pos5  =  signed'(DATA_BITS'('d5));

        rst             = 1'b1;
        in_valid        = 1'b0;
        in_data         = '0;
        activation_type = ACT_NONE;
        out_ready       = 1'b0;
        held_data       = '0;
        prev_out_data   = '0;
        prev_out_valid  = 1'b0;

        repeat (3) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // 1. Bypass (ACT_NONE) preserves negative signed value
        drive_beat(ACT_NONE, exp_neg25, 1'b1);
        check_cond(out_valid === 1'b1, "ACT_NONE out_valid");
        check_cond(out_data  === exp_neg25, "ACT_NONE negative pass-through");

        // 2. ReLU clamps negative to 0 and keeps positive
        drive_beat(ACT_RELU, exp_neg25, 1'b1);
        check_cond(out_valid === 1'b1, "ACT_RELU neg out_valid");
        check_cond(out_data  === '0, "ACT_RELU clamps -25 to 0");

        drive_beat(ACT_RELU, exp_pos18, 1'b1);
        check_cond(out_valid === 1'b1, "ACT_RELU pos out_valid");
        check_cond(out_data  === exp_pos18, "ACT_RELU keeps +18");

        // 3. 4-cycle downstream stall retention + drain/refill without drop or dup
        drive_beat(ACT_NONE, exp_pos12, 1'b1); // latch 12 into out_data
        check_cond(out_valid === 1'b1 && out_data === exp_pos12, "pre-stall beat is 12");
        held_data = out_data;

        @(negedge clk);
        out_ready       = 1'b0;
        activation_type = ACT_NONE;
        in_data         = exp_pos77;
        in_valid        = 1'b1;

        repeat (4) begin
            prev_out_data  = out_data;
            prev_out_valid = out_valid;
            @(posedge clk);
            #1; // settle after NBA
            $display("[STALL] t=%0t prev_v=%b prev_d=%0d -> out_v=%b out_r=%b in_r=%b acc=%b out_d=%0d",
                     $time, prev_out_valid, prev_out_data, out_valid, out_ready,
                     in_ready, dut.accept_beat, out_data);
            check_cond(out_valid === 1'b1, "stall keeps out_valid=1");
            check_cond(in_ready  === 1'b0, "stall deasserts in_ready");
            check_cond(out_data  === prev_out_data, "stall holds out_data steady");
        end

        check_cond(out_data === held_data, "stalled beat before drain matches held_data");
        @(negedge clk);
        out_ready = 1'b1;
        @(posedge clk); // drains held_data and latches 77
        #1;
        @(negedge clk);
        in_valid  = 1'b0;
        out_ready = 1'b0;
        check_cond(out_valid === 1'b1 && out_data === exp_pos77, "second beat not dropped");

        // Drain final beat
        @(negedge clk);
        out_ready = 1'b1;
        @(posedge clk);
        #1;
        @(negedge clk);
        out_ready = 1'b0;
        check_cond(out_valid === 1'b0, "drain clears out_valid");

        // 4. Invalid activation_type pulses error and suppresses out_valid
        drive_beat(ACT_BAD, exp_pos5, 1'b1);
        check_cond(error === 1'b1 && out_valid === 1'b0, "invalid activation_type error pulse");

        // 5. Synchronous reset recovery
        @(negedge clk);
        rst = 1'b1;
        @(posedge clk);
        #1;
        @(negedge clk);
        rst = 1'b0;
        check_cond(out_valid === 1'b0 && error === 1'b0 && in_ready === 1'b1, "post-reset idle");

        if (err_cnt == 0)
            $display("PASS: tb_cnn_activation (0 errors)");
        else
            $fatal(1, "FAIL: tb_cnn_activation (%0d errors)", err_cnt);
        $finish;
    end
endmodule
