`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module tb_cnn_inference_gate;
  localparam int IMAGE_BYTES = MAX_IMAGE_PAYLOAD_BYTES;
  localparam int ADDR_WIDTH  = $clog2(IMAGE_BYTES);
  localparam int CLK_PERIOD  = 10;

  logic                  clk = 1'b0;
  logic                  rst;

  logic                  req_valid;
  logic [7:0]            req_type;
  logic [7:0]            req_seq;

  logic                  frame_valid;
  logic                  buf_rd_en;
  logic                  buf_rd_valid;
  logic [7:0]            buf_rd_data;
  logic                  buf_rd_req;
  logic [ADDR_WIDTH-1:0] buf_rd_addr;

  logic                  input_load_ready;
  logic                  cnn_busy;
  logic                  cnn_done;
  logic                  preload_active;
  logic                  bank_a_wr_en;
  logic [ADDR_WIDTH-1:0] bank_a_wr_addr;
  logic signed [15:0]    bank_a_wr_data;
  logic                  cnn_start;

  logic                  gate_busy;
  logic                  infer_accepted;
  logic [7:0]            active_seq;
  logic                  err_valid;
  logic [7:0]            err_code;
  logic [7:0]            err_seq;

  logic [7:0]            mem_model [0:IMAGE_BYTES-1];
  int                    start_pulses = 0;
  int                    bank_a_writes = 0;
  int                    pass_cnt = 0;
  int                    fail_cnt = 0;

  cnn_inference_gate #(
    .IMAGE_BYTES (IMAGE_BYTES),
    .ADDR_WIDTH  (ADDR_WIDTH)
  ) dut (.*);

  always #(CLK_PERIOD/2) clk = ~clk;

  // Simple 1-cycle synchronous read model for cnn_input_buffer
  always_ff @(posedge clk) begin
    if (rst) begin
      buf_rd_en    <= 1'b0;
      buf_rd_valid <= 1'b0;
      buf_rd_data  <= 8'h00;
    end else begin
      buf_rd_en    <= buf_rd_req;
      buf_rd_valid <= buf_rd_req;
      if (buf_rd_req)
        buf_rd_data <= mem_model[buf_rd_addr];
    end
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      start_pulses  <= 0;
      bank_a_writes <= 0;
    end else begin
      if (cnn_start)      start_pulses  <= start_pulses + 1;
      if (bank_a_wr_en) bank_a_writes <= bank_a_writes + 1;
    end
  end

  task automatic check_cond(input bit cond, input string msg);
    if (cond) begin pass_cnt++; $display("[PASS] %s", msg); end
    else      begin fail_cnt++; $display("[FAIL] %s (t=%0t)", msg, $time); end
  endtask

  task automatic send_req(input byte rtype, input byte seq);
    @(negedge clk);
    req_valid = 1'b1;
    req_type  = rtype;
    req_seq   = seq;
    @(posedge clk);
    @(negedge clk);
    req_valid = 1'b0;
  endtask

  initial begin
    int cyc;
    for (int i = 0; i < IMAGE_BYTES; i++)
      mem_model[i] = byte'((i * 3 + 1) & 8'hFF);

    rst              = 1'b1;
    req_valid        = 1'b0;
    req_type         = 8'h00;
    req_seq          = 8'h00;
    frame_valid      = 1'b0;
    input_load_ready = 1'b1;
    cnn_busy         = 1'b0;
    cnn_done         = 1'b0;
    repeat (4) @(posedge clk);
    rst = 1'b0;
    @(posedge clk);

    // IG01: Reject INFERENCE_REQUEST without valid image
    send_req(PKT_TYPE_INFERENCE, 8'h01);
    @(posedge clk);
    check_cond(err_valid && (err_code == ERR_NO_VALID_IMAGE) && (start_pulses == 0),
               "IG01 reject inference without valid image");

    // IG02: Valid image + input_load_ready stalls during preload -> single cnn_start
    frame_valid      = 1'b1;
    input_load_ready = 1'b0;
    send_req(PKT_TYPE_INFERENCE, 8'h02);
    repeat (8) @(posedge clk);
    check_cond(preload_active && (bank_a_writes == 0), "IG02 stall holds preload");

    input_load_ready = 1'b1;
    cyc = 0;
    while ((start_pulses == 0) && (cyc < IMAGE_BYTES * 6 + 64)) begin
      @(posedge clk);
      cyc++;
    end
    check_cond((bank_a_writes == IMAGE_BYTES) && (start_pulses == 1) && (active_seq == 8'h02),
               "IG03 preload complete & exactly one cnn_start");

    // IG04: Duplicate request while busy returns ERR_BUSY without queuing
    cnn_busy = 1'b1;
    send_req(PKT_TYPE_INFERENCE, 8'h03);
    @(posedge clk);
    check_cond(err_valid && (err_code == ERR_BUSY) && (start_pulses == 1),
               "IG04 busy rejects request without queuing");

    // IG05: Complete inference, verify no queued second start
    @(negedge clk); cnn_done = 1'b1; cnn_busy = 1'b0;
    @(posedge clk);
    @(negedge clk); cnn_done = 1'b0;
    repeat (6) @(posedge clk);
    check_cond(!gate_busy && (start_pulses == 1), "IG05 no queued second start after done");

    $display("SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
    if (fail_cnt != 0) $fatal(1, "tb_cnn_inference_gate failed");
    $finish;
  end
endmodule
