`timescale 1ns/1ps
import dxl_tinycnn_config_pkg::*;

module tb_cnn_result_controller;
  localparam int CLK_PERIOD    = 10;
  localparam int NUM_CLASSES   = NUM_RESULT_CLASSES;
  localparam int PAYLOAD_BYTES = RESULT_PAYLOAD_BYTES;
  localparam int MAX_WAIT_CYC  = 500;

  logic                                   clk = 1'b0;
  logic                                   rst;

  logic                                   result_valid;
  logic [7:0]                             pred_class;
  logic signed [NUM_CLASSES-1:0][31:0]    scores;
  logic [31:0]                            cycle_count;
  logic [7:0]                             req_seq;

  logic                                   tx_hdr_valid;
  logic                                   tx_hdr_ready;
  logic [7:0]                             tx_type;
  logic [7:0]                             tx_seq;
  logic [15:0]                            tx_len;
  logic                                   tx_payload_valid;
  logic [7:0]                             tx_payload_data;
  logic                                   tx_payload_ready;
  logic                                   tx_done;

  logic                                   busy;
  logic                                   dup_suppressed;

  byte                                    rx_buf [0:PAYLOAD_BYTES-1];
  int                                     rx_count;
  int                                     pass_cnt = 0;
  int                                     fail_cnt = 0;
  bit                                     seen_dup;

  cnn_result_controller #(
    .NUM_CLASSES   (NUM_CLASSES),
    .PAYLOAD_BYTES (PAYLOAD_BYTES)
  ) dut (.*);

  always #(CLK_PERIOD/2) clk = ~clk;

  always_ff @(posedge clk) begin
    if (rst) begin
      seen_dup <= 1'b0;
    end else if (dup_suppressed) begin
      seen_dup <= 1'b1;
    end
  end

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
    result_valid     = 1'b0;
    pred_class       = 8'h00;
    scores           = '0;
    cycle_count      = 32'd0;
    req_seq          = 8'h00;
    tx_hdr_ready     = 1'b0;
    tx_payload_ready = 1'b0;
    tx_done          = 1'b0;
    rx_count         = 0;
    repeat (4) @(posedge clk);
    rst = 1'b0;
    @(posedge clk);
  endtask

  task automatic capture_tx_packet(
    input  bit inject_stalls,
    output bit timed_out
  );
    int stall_cnt = 0;
    int wait_cyc  = 0;
    rx_count      = 0;
    timed_out     = 1'b0;

    // Wait for tx_hdr_valid with bounded timeout
    while (!tx_hdr_valid && (wait_cyc < MAX_WAIT_CYC)) begin
      @(posedge clk);
      wait_cyc++;
    end
    if (!tx_hdr_valid) begin
      $display("[ERR] timeout waiting tx_hdr_valid (busy=%0b state=%0d)", busy, dut.state_q);
      timed_out = 1'b1;
      return;
    end

    // Header handshake (with optional stall)
    tx_hdr_ready = 1'b0;
    if (inject_stalls) repeat (4) @(posedge clk);
    @(negedge clk);
    tx_hdr_ready = 1'b1;
    @(posedge clk);
    @(negedge clk);
    tx_hdr_ready = 1'b0;

    // Payload capture with bounded watchdog
    wait_cyc = 0;
    while ((rx_count < PAYLOAD_BYTES) && (wait_cyc < MAX_WAIT_CYC)) begin
      if (inject_stalls && ((rx_count % 4) == 1) && (stall_cnt < 3)) begin
        @(negedge clk);
        tx_payload_ready = 1'b0;
        stall_cnt++;
        @(posedge clk);
        wait_cyc++;
      end else begin
        stall_cnt = 0;
        @(negedge clk);
        tx_payload_ready = 1'b1;
        @(posedge clk);
        wait_cyc++;
        if (tx_payload_valid && tx_payload_ready) begin
          rx_buf[rx_count] = tx_payload_data;
          rx_count++;
          wait_cyc = 0;
        end
      end
    end

    @(negedge clk);
    tx_payload_ready = 1'b0;

    if (rx_count < PAYLOAD_BYTES) begin
      $display("[ERR] payload timeout rx_count=%0d/%0d state=%0d tx_pvalid=%0b",
               rx_count, PAYLOAD_BYTES, dut.state_q, tx_payload_valid);
      timed_out = 1'b1;
      return;
    end

    // Wait until DUT reaches RC_WAIT_TX before pulsing tx_done
    wait_cyc = 0;
    while ((dut.state_q != 2'd3) && (wait_cyc < 32)) begin
      @(posedge clk);
      wait_cyc++;
    end

    @(negedge clk);
    tx_done = 1'b1;
    @(posedge clk);
    @(negedge clk);
    tx_done = 1'b0;
    @(posedge clk);
  endtask

  initial begin
    logic [31:0] rx_score0, rx_score1, rx_score2, rx_score3, rx_cycles;
    bit          to_flag;

    reset_dut();

    // RC01: Reset state
    check_cond(!busy && !tx_hdr_valid && !tx_payload_valid && !dup_suppressed,
               "RC01 reset state");

    // RC02..RC06: Latch 21B LE payload + echo SEQ with clean TX
    @(negedge clk);
    pred_class   = 8'd2;
    scores[0]    = -32'sd125;
    scores[1]    =  32'sd4096;
    scores[2]    =  32'sd123456;
    scores[3]    = -32'sd1;
    cycle_count  = 32'h1234_5678;
    req_seq      = 8'hA5;
    result_valid = 1'b1;
    @(posedge clk);
    @(negedge clk);
    result_valid = 1'b0;

    pred_class   = 8'd0;
    scores       = '0;
    cycle_count  = 32'd0;
    req_seq      = 8'hFF;

    check_cond(busy && tx_hdr_valid && (tx_type == PKT_TYPE_RESULT) &&
               (tx_seq == 8'hA5) && (tx_len == 16'd21),
               "RC02..RC03 header fields & SEQ echo");

    capture_tx_packet(1'b0, to_flag);

    rx_score0 = {rx_buf[4],  rx_buf[3],  rx_buf[2],  rx_buf[1]};
    rx_score1 = {rx_buf[8],  rx_buf[7],  rx_buf[6],  rx_buf[5]};
    rx_score2 = {rx_buf[12], rx_buf[11], rx_buf[10], rx_buf[9]};
    rx_score3 = {rx_buf[16], rx_buf[15], rx_buf[14], rx_buf[13]};
    rx_cycles = {rx_buf[20], rx_buf[19], rx_buf[18], rx_buf[17]};

    check_cond(!to_flag && (rx_count == 21) && (rx_buf[0] == 8'd2) &&
               (rx_score0 == -32'sd125) && (rx_score1 == 32'sd4096) &&
               (rx_score2 == 32'sd123456) && (rx_score3 == -32'sd1) &&
               (rx_cycles == 32'h1234_5678),
               "RC04..RC06 21B Little Endian payload & snapshot stability");

    // RC07..RC09: TX stalls & duplicate suppression while busy
    seen_dup = 1'b0;
    @(negedge clk);
    pred_class   = 8'd1;
    scores[0]    = 32'sd11;
    scores[1]    = 32'sd22;
    scores[2]    = 32'sd33;
    scores[3]    = 32'sd44;
    cycle_count  = 32'h0000_BEEF;
    req_seq      = 8'h5A;
    result_valid = 1'b1;
    @(posedge clk);
    @(negedge clk);
    result_valid = 1'b0;

    @(negedge clk);
    result_valid = 1'b1;
    @(posedge clk);
    @(negedge clk);
    result_valid = 1'b0;

    capture_tx_packet(1'b1, to_flag);
    rx_cycles = {rx_buf[20], rx_buf[19], rx_buf[18], rx_buf[17]};
    check_cond(!to_flag && seen_dup && (rx_buf[0] == 8'd1) &&
               (rx_cycles == 32'h0000_BEEF) && !busy,
               "RC07..RC09 TX stall preservation & duplicate suppression");

    // RC10..RC12: Sticky result_valid does not re-trigger after returning to IDLE
    seen_dup = 1'b0;
    @(negedge clk);
    pred_class   = 8'd3;
    req_seq      = 8'h77;
    result_valid = 1'b1;
    @(posedge clk);
    capture_tx_packet(1'b0, to_flag);
    repeat (3) @(posedge clk);
    check_cond(!to_flag && seen_dup && !busy, "RC10..RC12 sticky result_valid suppressed");
    @(negedge clk);
    result_valid = 1'b0;
    repeat (2) @(posedge clk);
    check_cond(!busy && !tx_hdr_valid, "RC12 rearmed cleanly after result_valid deasserts");

    $display("SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
    if (fail_cnt != 0) $fatal(1, "tb_cnn_result_controller failed");
    $finish;
  end
endmodule
