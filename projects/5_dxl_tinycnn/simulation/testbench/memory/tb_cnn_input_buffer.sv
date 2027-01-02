`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module tb_cnn_input_buffer;
  localparam int DEPTH      = MAX_IMAGE_PAYLOAD_BYTES;
  localparam int DATA_WIDTH = 8;
  localparam int ADDR_WIDTH = $clog2(DEPTH);
  localparam int CLK_PERIOD = 10;

  logic                  clk = 1'b0;
  logic                  rst;
  logic                  wr_en;
  logic [ADDR_WIDTH-1:0] wr_addr;
  logic [DATA_WIDTH-1:0] wr_data;
  logic                  wr_ack;
  logic                  wr_err;
  logic                  commit_frame;
  logic                  invalidate_frame;
  logic                  busy_lock;
  logic                  rd_en;
  logic [ADDR_WIDTH-1:0] rd_addr;
  logic [DATA_WIDTH-1:0] rd_data;
  logic                  rd_valid;
  logic                  rd_err;
  logic                  frame_valid;
  logic [ADDR_WIDTH:0]   byte_count;
  logic                  busy_locked;

  int pass_cnt = 0;
  int fail_cnt = 0;

  cnn_input_buffer #(
    .DEPTH      (DEPTH),
    .DATA_WIDTH (DATA_WIDTH),
    .ADDR_WIDTH (ADDR_WIDTH)
  ) dut (.*);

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

  task automatic reset_dut();
    rst              = 1'b1;
    wr_en            = 1'b0;
    wr_addr          = '0;
    wr_data          = '0;
    commit_frame     = 1'b0;
    invalidate_frame = 1'b0;
    busy_lock        = 1'b0;
    rd_en            = 1'b0;
    rd_addr          = '0;
    repeat (4) @(posedge clk);
    rst = 1'b0;
    @(posedge clk);
  endtask

  task automatic write_byte(input int addr, input byte data);
    @(negedge clk);
    wr_en   = 1'b1;
    wr_addr = ADDR_WIDTH'(addr);
    wr_data = data;
    @(posedge clk);
    @(negedge clk);
    wr_en   = 1'b0;
    wr_addr = '0;
    wr_data = '0;
  endtask

  task automatic read_byte(input int addr, output byte data, output bit valid, output bit err);
    @(negedge clk);
    rd_en   = 1'b1;
    rd_addr = ADDR_WIDTH'(addr);
    @(posedge clk);
    @(negedge clk);
    rd_en   = 1'b0;
    rd_addr = '0;
    #1;
    data  = rd_data;
    valid = rd_valid;
    err   = rd_err;
  endtask

  initial begin
    byte rdata;
    bit  rvalid, rerr;

    reset_dut();

    // IB01: Reset defaults
    check_cond(!frame_valid && (byte_count == 0) && !busy_locked, "IB01 reset state");

    // IB02..IB03: Commit blocked on partial frame (<3072 bytes)
    write_byte(0, 8'h11);
    write_byte(1, 8'h22);
    @(negedge clk); commit_frame = 1'b1;
    @(posedge clk);
    @(negedge clk); commit_frame = 1'b0;
    #1;
    check_cond(!frame_valid && (byte_count == 2), "IB02..IB03 partial commit rejected");

    // IB04..IB06: Load all 3,072 HWC bytes, verify frame_valid stays 0 until commit
    for (int i = 0; i < DEPTH; i++) begin
      write_byte(i, byte'((i * 7 + 3) & 8'hFF));
    end
    check_cond(!frame_valid && (byte_count == DEPTH), "IB04..IB05 3072 bytes staged pre-commit");

    @(negedge clk); commit_frame = 1'b1;
    @(posedge clk);
    @(negedge clk); commit_frame = 1'b0;
    #1;
    check_cond(frame_valid, "IB06 post-commit frame_valid asserted");

    // IB07..IB09: Synchronous read latency & HWC corner verification
    read_byte(0, rdata, rvalid, rerr);
    check_cond(rvalid && !rerr && (rdata == 8'h03), "IB07 sync read addr 0");

    read_byte(DEPTH - 1, rdata, rvalid, rerr);
    check_cond(rvalid && !rerr && (rdata == byte'(((DEPTH - 1) * 7 + 3) & 8'hFF)),
               "IB08 sync read addr 3071");

    // IB10..IB11: Busy lock rejects writes and preserves frame_valid
    @(negedge clk); busy_lock = 1'b1;
    write_byte(0, 8'hFF);
    #1;
    check_cond(wr_err && !wr_ack && frame_valid && busy_locked, "IB10..IB11 busy lock blocks write");

    // IB12..IB13: Read still works during busy_lock
    read_byte(0, rdata, rvalid, rerr);
    check_cond(rvalid && !rerr && (rdata == 8'h03), "IB12..IB13 read allowed under busy lock");

    // IB14: Invalid write address rejected
    @(negedge clk); busy_lock = 1'b0;
    write_byte(DEPTH, 8'hAA);
    #1;
    check_cond(wr_err && !wr_ack, "IB14 out-of-range write rejected");

    // IB15: Invalidate clears frame_valid & byte_count
    @(negedge clk); invalidate_frame = 1'b1;
    @(posedge clk);
    @(negedge clk); invalidate_frame = 1'b0;
    #1;
    check_cond(!frame_valid && (byte_count == 0), "IB15 invalidate clears state");

    $display("SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
    if (fail_cnt != 0) $fatal(1, "tb_cnn_input_buffer failed");
    $finish;
  end
endmodule
