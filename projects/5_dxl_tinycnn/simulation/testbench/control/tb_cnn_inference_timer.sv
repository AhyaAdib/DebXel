`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module tb_cnn_inference_timer;
  localparam int CLK_PERIOD = 10;

  logic        clk = 1'b0;
  logic        rst;
  logic        cnn_start;
  logic        cnn_busy;
  logic        cnn_done;
  logic        tx_active;
  logic        running;
  logic        frozen;
  logic        saturated;
  logic [31:0] cycle_count;

  int          pass_cnt = 0;
  int          fail_cnt = 0;

  cnn_inference_timer #(.CLK_HZ(12_000_000)) dut (.*);

  always #(CLK_PERIOD/2) clk = ~clk;

  task automatic check_cond(input bit cond, input string msg);
    if (cond) begin
      pass_cnt++;
      $display("[PASS] %s", msg);
    end else begin
      fail_cnt++;
      $display("[FAIL] %s (t=%0t)", msg, $time);
    end
  endtask

  task automatic step_cycles(input int n);
    repeat (n) @(posedge clk);
  endtask

  initial begin
    logic [31:0] latched_cycles;

    // TM01: Reset clears counter, running, frozen, saturated
    rst       = 1'b1;
    cnn_start = 1'b0;
    cnn_busy  = 1'b0;
    cnn_done  = 1'b0;
    tx_active = 1'b0;
    step_cycles(4);
    rst = 1'b0;
    @(posedge clk);
    #1;
    check_cond(!running && !frozen && !saturated && (cycle_count == 32'd0),
               "TM01 reset state");

    // TM02: Preload / idle with tx_active does NOT advance timer
    tx_active = 1'b1;
    step_cycles(10);
    #1;
    check_cond((cycle_count == 32'd0) && !running, "TM02 idle/TX does not count");
    tx_active = 1'b0;

    // TM03..TM04: Start + CNN-only active counting
    @(negedge clk);
    cnn_start = 1'b1;
    cnn_busy  = 1'b1;
    @(posedge clk);
    @(negedge clk);
    cnn_start = 1'b0;

    step_cycles(25);
    #1;
    check_cond(running && !frozen && (cycle_count == 32'd25),
               "TM03..TM04 active count == 25");

    // TM05: Freeze on cnn_done
   @(negedge clk);
    cnn_done = 1'b1;
    cnn_busy = 1'b0;
    @(posedge clk);
    @(negedge clk);
    cnn_done = 1'b0;
    #1;
    latched_cycles = cycle_count;
    check_cond(!running && frozen && (latched_cycles == 32'd25),
               $sformatf("TM05 freeze on cnn_done (cycles=%0d)", latched_cycles));
    // TM06..TM07: Hold across TX active & idle cycles
    tx_active = 1'b1;
    step_cycles(40);
    tx_active = 1'b0;
    step_cycles(15);
    #1;
    check_cond(frozen && (cycle_count == latched_cycles),
               "TM06..TM07 hold across TX");

    // TM08: Clear & restart on next cnn_start
    @(negedge clk);
    cnn_start = 1'b1;
    cnn_busy  = 1'b1;
    @(posedge clk);
    @(negedge clk);
    cnn_start = 1'b0;
    step_cycles(5);
    #1;
    check_cond(running && !frozen && (cycle_count == 32'd5),
               "TM08 clear and restart on next start");

    // TM09: Mid-run reset recovery
    @(negedge clk);
    rst = 1'b1;
    @(posedge clk);
    @(negedge clk);
    rst = 1'b0;
    @(posedge clk);
    #1;
    check_cond(!running && !frozen && !saturated && (cycle_count == 32'd0),
               "TM09 mid-run reset clears timer");

    $display("SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
    if (fail_cnt != 0) $fatal(1, "tb_cnn_inference_timer failed");
    $finish;
  end
endmodule
