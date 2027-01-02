`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module tb_cnn_input_controller;
  localparam int IMAGE_BYTES = MAX_IMAGE_PAYLOAD_BYTES;
  localparam int ADDR_WIDTH  = $clog2(IMAGE_BYTES);
  localparam int CLK_PERIOD  = 10;

  logic                  clk = 1'b0;
  logic                  rst;

  logic                  pkt_hdr_valid;
  logic [7:0]            pkt_type;
  logic [7:0]            pkt_seq;
  logic [15:0]           pkt_len;
  logic                  pkt_payload_valid;
  logic [7:0]            pkt_payload_data;
  logic                  pkt_payload_ready;
  logic                  pkt_done;
  logic                  pkt_crc_ok;
  logic                  pkt_err_valid;
  logic [7:0]            pkt_err_code;

  logic                  cnn_busy;
  logic                  preload_active;

  logic                  buf_wr_en;
  logic [ADDR_WIDTH-1:0] buf_wr_addr;
  logic [7:0]            buf_wr_data;
  logic                  buf_wr_ack;
  logic                  buf_wr_err;
  logic                  buf_commit_frame;
  logic                  buf_invalidate_frame;
  logic                  buf_busy_lock;
  logic                  buf_frame_valid;
  logic [ADDR_WIDTH:0]   buf_byte_count;

  logic                  scaled_valid;
  logic signed [15:0]    scaled_data;
  logic [ADDR_WIDTH-1:0] scaled_addr;

  logic                  frame_ready;
  logic [7:0]            last_seq;
  logic                  err_valid;
  logic [7:0]            err_code;
  logic [7:0]            err_seq;

  // Match ADDR_WIDTH (12 bits) to avoid VRFC 10-3091 and Z on rd_addr
  logic [ADDR_WIDTH-1:0] rd_addr_dummy;
  logic [7:0]            rd_data_dummy;
  logic                  rd_valid_dummy;
  logic                  rd_err_dummy;
  logic                  buf_busy_locked_dummy;

  int                    pass_cnt = 0;
  int                    fail_cnt = 0;
  int                    scaled_cnt = 0;
  bit                    seen_err;
  logic [7:0]            latched_err;

  cnn_input_buffer #(
    .DEPTH      (IMAGE_BYTES),
    .DATA_WIDTH (8),
    .ADDR_WIDTH (ADDR_WIDTH)
  ) u_buf (
    .clk              (clk),
    .rst              (rst),
    .wr_en            (buf_wr_en),
    .wr_addr          (buf_wr_addr),
    .wr_data          (buf_wr_data),
    .wr_ack           (buf_wr_ack),
    .wr_err           (buf_wr_err),
    .commit_frame     (buf_commit_frame),
    .invalidate_frame (buf_invalidate_frame),
    .busy_lock        (buf_busy_lock),
    .rd_en            (1'b0),
    .rd_addr          (rd_addr_dummy),
    .rd_data          (rd_data_dummy),
    .rd_valid         (rd_valid_dummy),
    .rd_err           (rd_err_dummy),
    .frame_valid      (buf_frame_valid),
    .byte_count       (buf_byte_count),
    .busy_locked      (buf_busy_locked_dummy)
  );

  cnn_input_controller #(
    .IMAGE_BYTES (IMAGE_BYTES),
    .ADDR_WIDTH  (ADDR_WIDTH)
  ) dut (.*);

  always #(CLK_PERIOD/2) clk = ~clk;

  always_ff @(posedge clk) begin
    if (rst) begin
      seen_err    <= 1'b0;
      latched_err <= 8'h00;
      scaled_cnt  <= 0;
    end else begin
      if (err_valid) begin
        seen_err    <= 1'b1;
        latched_err <= err_code;
      end
      if (scaled_valid) begin
        scaled_cnt <= scaled_cnt + 1;
      end
    end
  end

  task automatic clear_err();
    @(posedge clk);
    seen_err    = 1'b0;
    latched_err = 8'h00;
    scaled_cnt  = 0;
  endtask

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
    rst               = 1'b1;
    rd_addr_dummy     = '0;
    pkt_hdr_valid     = 1'b0;
    pkt_type          = 8'h00;
    pkt_seq           = 8'h00;
    pkt_len           = 16'd0;
    pkt_payload_valid = 1'b0;
    pkt_payload_data  = 8'h00;
    pkt_done          = 1'b0;
    pkt_crc_ok        = 1'b0;
    pkt_err_valid     = 1'b0;
    pkt_err_code      = 8'h00;
    cnn_busy          = 1'b0;
    preload_active    = 1'b0;
    repeat (4) @(posedge clk);
    rst = 1'b0;
    @(posedge clk);
  endtask

  task automatic send_image_frame(
    input  byte seq,
    input  int  n_bytes,
    input  int  declared_len,
    input  bit  crc_ok,
    input  int  seed,
    input  bit  expect_hdr_reject = 1'b0,
    input  bit  send_done_early   = 1'b0,
    output bit  timed_out
  );
    int wait_cyc;
    timed_out = 1'b0;

    @(negedge clk);
    pkt_hdr_valid = 1'b1;
    pkt_type      = PKT_TYPE_IMAGE;
    pkt_seq       = seq;
    pkt_len       = 16'(declared_len);
    @(posedge clk);
    @(negedge clk);
    pkt_hdr_valid = 1'b0;

    if (expect_hdr_reject) begin
      repeat (4) @(posedge clk);
      return;
    end

    for (int i = 0; i < n_bytes; i++) begin
      wait_cyc = 0;
      while (!pkt_payload_ready && !err_valid && wait_cyc < 64) begin
        @(posedge clk);
        wait_cyc++;
      end
      if (err_valid) return;
      if (!pkt_payload_ready) begin
        $display("[ERR] timeout waiting pkt_payload_ready seq=0x%02h i=%0d", seq, i);
        timed_out = 1'b1;
        return;
      end
      @(negedge clk);
      pkt_payload_valid = 1'b1;
      pkt_payload_data  = byte'((i + seed) & 8'hFF);
      @(posedge clk);
      @(negedge clk);
      pkt_payload_valid = 1'b0;
    end

    if (send_done_early || !expect_hdr_reject) begin
      @(negedge clk);
      pkt_done   = 1'b1;
      pkt_crc_ok = crc_ok;
      @(posedge clk);
      @(negedge clk);
      pkt_done   = 1'b0;
      pkt_crc_ok = 1'b0;
    end

    repeat (4) @(posedge clk);
  endtask

  initial begin
    bit to_flag;
    reset_dut();

    // IC01..IC02: Reset & initial idle state
    check_cond(!frame_ready && (last_seq == 8'h00), "IC01..IC02 reset state");

    // IC03..IC05: Exact 3,072-byte valid image frame commits & scales UINT8->INT16
    clear_err();
    send_image_frame(8'h10, IMAGE_BYTES, IMAGE_BYTES, 1'b1, 1, 1'b0, 1'b0, to_flag);
    check_cond(!to_flag && frame_ready && (last_seq == 8'h10) &&
               (scaled_cnt == IMAGE_BYTES) && !seen_err,
               "IC03..IC05 valid 3072B commit & scaling");

    // IC06..IC08: Declared invalid length (<3072B) rejected at header without committing
    clear_err();
    send_image_frame(8'h11, 100, 100, 1'b1, 2, 1'b1, 1'b0, to_flag);
    check_cond(!to_flag && seen_err && (latched_err == ERR_INVALID_LENGTH),
               "IC06..IC08 header invalid length rejected");

    // IC06b: Declared 3072B but truncated mid-stream (100B + pkt_done) rejected
    clear_err();
    send_image_frame(8'h15, 100, IMAGE_BYTES, 1'b1, 5, 1'b0, 1'b1, to_flag);
    check_cond(!to_flag && seen_err && (latched_err == ERR_INVALID_LENGTH),
               "IC06b truncated stream rejected");

    // IC09..IC11: Invalid CRC rejected & invalidates buffer
    clear_err();
    send_image_frame(8'h12, IMAGE_BYTES, IMAGE_BYTES, 1'b0, 3, 1'b0, 1'b0, to_flag);
    check_cond(!to_flag && seen_err && (latched_err == ERR_CRC_MISMATCH) && !frame_ready,
               "IC09..IC11 CRC mismatch rejected");

    // IC12..IC13: Busy / preload lock rejects new image with ERR_BUSY
    clear_err();
    cnn_busy = 1'b1;
    @(negedge clk);
    pkt_hdr_valid = 1'b1;
    pkt_type      = PKT_TYPE_IMAGE;
    pkt_seq       = 8'h13;
    pkt_len       = 16'(IMAGE_BYTES);
    @(posedge clk);
    @(negedge clk);
    pkt_hdr_valid = 1'b0;
    repeat (4) @(posedge clk);
    check_cond(seen_err && (latched_err == ERR_BUSY), "IC12..IC13 busy rejects image");

    // IC14..IC16: Clean re-preload after busy clears
    cnn_busy = 1'b0;
    clear_err();
    send_image_frame(8'h14, IMAGE_BYTES, IMAGE_BYTES, 1'b1, 9, 1'b0, 1'b0, to_flag);
    check_cond(!to_flag && frame_ready && (last_seq == 8'h14) &&
               (scaled_cnt == IMAGE_BYTES) && !seen_err,
               "IC14..IC16 clean re-preload");

    $display("SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
    if (fail_cnt != 0) $fatal(1, "tb_cnn_input_controller failed");
    $finish;
  end
endmodule
