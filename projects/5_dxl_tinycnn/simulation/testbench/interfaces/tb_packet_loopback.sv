`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_packet_loopback;
  import dxl_tinycnn_config_pkg::*;

  localparam int UART_DIV   = 8;
  localparam int CLK_PERIOD = 10;
  localparam int FIFO_DEPTH = 64;

  logic clk = 1'b0;
  logic rst;

  always #(CLK_PERIOD/2) clk = ~clk;

  logic        tb_to_dut_tx;
  logic        dut_to_tb_rx;

  // uart_rx -> cnn_packet_rx
  logic [7:0]  uart_rx_data;
  logic        uart_rx_valid;
  logic        pkt_rx_ready;

  // cnn_packet_rx outputs
  logic        rx_pkt_valid;
  logic        rx_pkt_ready;
  logic [7:0]  rx_pkt_type;
  logic [7:0]  rx_pkt_seq;
  logic [15:0] rx_payload_len;
  logic [7:0]  rx_payload_data;
  logic        rx_payload_valid;
  logic        rx_payload_ready;
  logic [15:0] rx_payload_idx;
  logic        rx_pkt_err;
  logic [7:0]  rx_err_code;
  logic [7:0]  rx_err_seq;
  logic [7:0]  rx_err_type;

  // cnn_packet_tx control
  logic        tx_pkt_start;
  logic [7:0]  tx_pkt_type;
  logic [7:0]  tx_pkt_seq;
  logic [15:0] tx_pkt_len;
  logic        tx_pkt_ready;
  logic [7:0]  tx_payload_data;
  logic        tx_payload_valid;
  logic        tx_payload_ready;
  logic [15:0] tx_payload_idx;
  logic        tx_busy;
  logic        tx_done;

  // cnn_packet_tx -> sync_fifo -> uart_tx
  logic [7:0]  pkt_tx_data;
  logic        pkt_tx_valid;
  logic        pkt_tx_ready;

  logic        fifo_wr_en;
  logic        fifo_full;
  logic        fifo_rd_en;
  logic [7:0]  fifo_rd_data;
  logic        fifo_empty;

  logic        uart_tx_busy;
  logic        uart_tx_start;
  logic        fifo_rd_en_q;
  logic        fifo_drain_en = 1'b1;

  // TB-side UART RX for loopback capture
  logic [7:0]  cap_byte;
  logic        cap_valid;

  byte         rx_payload_buf[$];
  int          pass_cnt = 0;
  int          fail_cnt = 0;

  // Sticky error latch so single-cycle packet_error pulses are never missed
  bit          err_seen_sticky;
  logic [7:0]  err_code_sticky;

  uart_rx #(.CLKS_PER_BIT(UART_DIV)) u_uart_rx (
    .clk       (clk),
    .rst       (rst),
    .rx_serial (tb_to_dut_tx),
    .rx_data   (uart_rx_data),
    .rx_valid  (uart_rx_valid)
  );

  cnn_packet_rx u_pkt_rx (
    .clk             (clk),
    .rst             (rst),
    .rx_data         (uart_rx_data),
    .rx_valid        (uart_rx_valid),
    .rx_ready        (pkt_rx_ready),
    .packet_valid    (rx_pkt_valid),
    .packet_ready    (rx_pkt_ready),
    .packet_type     (rx_pkt_type),
    .packet_sequence (rx_pkt_seq),
    .payload_length  (rx_payload_len),
    .payload_data    (rx_payload_data),
    .payload_valid   (rx_payload_valid),
    .payload_ready   (rx_payload_ready),
    .payload_index   (rx_payload_idx),
    .packet_error    (rx_pkt_err),
    .error_code      (rx_err_code),
    .error_sequence  (rx_err_seq),
    .error_pkt_type  (rx_err_type)
  );

  cnn_packet_tx u_pkt_tx (
    .clk             (clk),
    .rst             (rst),
    .pkt_start       (tx_pkt_start),
    .pkt_type        (tx_pkt_type),
    .pkt_sequence    (tx_pkt_seq),
    .pkt_length      (tx_pkt_len),
    .pkt_ready       (tx_pkt_ready),
    .payload_data    (tx_payload_data),
    .payload_valid   (tx_payload_valid),
    .payload_ready   (tx_payload_ready),
    .payload_index   (tx_payload_idx),
    .tx_data         (pkt_tx_data),
    .tx_valid        (pkt_tx_valid),
    .tx_ready        (pkt_tx_ready),
    .tx_busy         (tx_busy),
    .tx_done         (tx_done)
  );

  assign fifo_wr_en   = pkt_tx_valid && !fifo_full;
  assign pkt_tx_ready = !fifo_full;

  sync_fifo #(.DATA_WIDTH(8), .DEPTH(FIFO_DEPTH)) u_tx_fifo (
    .clk   (clk),
    .rst   (rst),
    .wr_en (fifo_wr_en),
    .din   (pkt_tx_data),
    .rd_en (fifo_rd_en),
    .dout  (fifo_rd_data),
    .full  (fifo_full),
    .empty (fifo_empty)
  );

  // Account for sync_fifo's 1-cycle registered dout latency before starting uart_tx
  assign fifo_rd_en    = fifo_drain_en && !fifo_empty && !uart_tx_busy && !fifo_rd_en_q;
  assign uart_tx_start = fifo_rd_en_q && !uart_tx_busy;

  always_ff @(posedge clk) begin
    if (rst)
      fifo_rd_en_q <= 1'b0;
    else if (uart_tx_start)
      fifo_rd_en_q <= 1'b0;
    else if (fifo_rd_en)
      fifo_rd_en_q <= 1'b1;
  end

  uart_tx #(.CLKS_PER_BIT(UART_DIV)) u_uart_tx (
    .clk       (clk),
    .rst       (rst),
    .tx_start  (uart_tx_start),
    .tx_data   (fifo_rd_data),
    .tx_serial (dut_to_tb_rx),
    .tx_busy   (uart_tx_busy)
  );

  uart_rx #(.CLKS_PER_BIT(UART_DIV)) u_tb_uart_rx (
    .clk       (clk),
    .rst       (rst),
    .rx_serial (dut_to_tb_rx),
    .rx_data   (cap_byte),
    .rx_valid  (cap_valid)
  );

  logic rx_prev_valid;
  always_ff @(posedge clk) begin
    if (rst) begin
      rx_prev_valid   <= 1'b0;
      err_seen_sticky <= 1'b0;
      err_code_sticky <= 8'h00;
      rx_payload_buf.delete();
    end else begin
      rx_prev_valid <= rx_pkt_valid;
      if (rx_pkt_valid && !rx_prev_valid) begin
        rx_payload_buf.delete();
        err_seen_sticky <= 1'b0;
        err_code_sticky <= 8'h00;
      end
      if (rx_payload_valid && rx_payload_ready)
        rx_payload_buf.push_back(rx_payload_data);
      if (rx_pkt_err) begin
        err_seen_sticky <= 1'b1;
        err_code_sticky <= rx_err_code;
      end
    end
  end

  byte tx_pay_queue[$];
  always_comb begin
    tx_payload_valid = (tx_pay_queue.size() > 0);
    tx_payload_data  = (tx_pay_queue.size() > 0) ? tx_pay_queue[0] : 8'h00;
  end
  always_ff @(posedge clk) begin
    if (rst) begin
      tx_pay_queue.delete();
    end else if (tx_payload_valid && tx_payload_ready) begin
      void'(tx_pay_queue.pop_front());
    end
  end

  task automatic clear_err_sticky();
    @(posedge clk);
    err_seen_sticky = 1'b0;
    err_code_sticky = 8'h00;
  endtask

  task automatic apply_reset();
    rst              = 1'b1;
    tb_to_dut_tx     = 1'b1;
    rx_pkt_ready     = 1'b1;
    rx_payload_ready = 1'b1;
    tx_pkt_start     = 1'b0;
    tx_pkt_type      = 8'h00;
    tx_pkt_seq       = 8'h00;
    tx_pkt_len       = 16'd0;
    fifo_drain_en    = 1'b1;
    tx_pay_queue.delete();
    repeat (8) @(posedge clk);
    rst = 1'b0;
    repeat (4) @(posedge clk);
  endtask

  task automatic send_uart_byte(input byte b);
    tb_to_dut_tx = 1'b0;
    repeat (UART_DIV) @(posedge clk);
    for (int i = 0; i < 8; i++) begin
      tb_to_dut_tx = b[i];
      repeat (UART_DIV) @(posedge clk);
    end
    tb_to_dut_tx = 1'b1;
    repeat (UART_DIV) @(posedge clk);
  endtask

  function automatic logic [15:0] frame_crc(
    input byte ptype, input byte seq, input byte payload[], input int len
  );
    logic [15:0] c = CRC16_INIT;
    c = crc16_ccitt_false_byte(c, ptype);
    c = crc16_ccitt_false_byte(c, seq);
    c = crc16_ccitt_false_byte(c, len[7:0]);
    c = crc16_ccitt_false_byte(c, len[15:8]);
    for (int i = 0; i < len; i++)
      c = crc16_ccitt_false_byte(c, payload[i]);
    return c;
  endfunction

  function automatic bit verify_captured_frame(input byte frame[$]);
    int          len;
    byte         pay[];
    logic [15:0] calc_crc;
    logic [15:0] rx_crc;

    if (frame.size() < 8) return 1'b0;
    if (frame[0] != SYNC_BYTE_0 || frame[1] != SYNC_BYTE_1) return 1'b0;
    len = {frame[5], frame[4]};
    if (frame.size() != (8 + len)) return 1'b0;
    pay = new[len];
    for (int i = 0; i < len; i++) pay[i] = frame[6 + i];
    calc_crc = frame_crc(frame[2], frame[3], pay, len);
    rx_crc   = {frame[6 + len + 1], frame[6 + len]};
    return (calc_crc == rx_crc);
  endfunction

  task automatic dump_frame(input string tag, input byte frame[$]);
    string s = "";
    for (int i = 0; i < frame.size(); i++)
      s = {s, $sformatf("%02h ", frame[i])};
    $display("[DBG] %s size=%0d bytes=[%s]", tag, frame.size(), s);
  endtask

  task automatic send_frame(
    input byte sync0, input byte sync1, input byte ptype, input byte seq,
    input byte payload[], input int len, input bit corrupt_crc = 1'b0
  );
    logic [15:0] crc = frame_crc(ptype, seq, payload, len);
    if (corrupt_crc) crc ^= 16'h0001;
    send_uart_byte(sync0);
    send_uart_byte(sync1);
    send_uart_byte(ptype);
    send_uart_byte(seq);
    send_uart_byte(len[7:0]);
    send_uart_byte(len[15:8]);
    for (int i = 0; i < len; i++) send_uart_byte(payload[i]);
    send_uart_byte(crc[7:0]);
    send_uart_byte(crc[15:8]);
  endtask

  task automatic wait_rx_event(
    input int max_cycles,
    output bit seen_valid,
    output bit seen_err,
    output logic [7:0] latched_err_code
  );
    seen_valid       = 1'b0;
    seen_err         = 1'b0;
    latched_err_code = 8'h00;
    for (int cyc = 0; cyc < max_cycles; cyc++) begin
      @(posedge clk);
      if (rx_pkt_valid) seen_valid = 1'b1;
      if (err_seen_sticky || rx_pkt_err) begin
        seen_err         = 1'b1;
        latched_err_code = rx_pkt_err ? rx_err_code : err_code_sticky;
      end
      if (seen_valid || seen_err) break;
    end
  endtask

  task automatic capture_uart_bytes(
    input int expected_bytes,
    input int timeout_cycles,
    output byte frame[$]
  );
    int idle_cnt = 0;
    frame.delete();
    for (int cyc = 0; cyc < timeout_cycles; cyc++) begin
      @(posedge clk);
      if (cap_valid) begin
        frame.push_back(cap_byte);
        idle_cnt = 0;
        if (frame.size() >= expected_bytes) break;
      end else if (frame.size() > 0) begin
        idle_cnt++;
        if (idle_cnt > UART_DIV * 14) break;
      end
    end
  endtask

  task automatic check_cond(input bit cond, input string msg);
    if (cond) begin pass_cnt++; $display("[PASS] %s", msg); end
    else      begin fail_cnt++; $display("[FAIL] %s (t=%0t)", msg, $time); end
  endtask

  initial begin
    byte pay[];
    byte tx_frame[$];
    bit  got_valid, got_err;
    logic [7:0] err_latched;

    apply_reset();

    // LOOP01: Valid INFERENCE RX + TX loopback
    clear_err_sticky();
    pay = new[0];
    fork
      send_frame(SYNC_BYTE_0, SYNC_BYTE_1, PKT_TYPE_INFERENCE, 8'h11, pay, 0);
      wait_rx_event(8000, got_valid, got_err, err_latched);
    join
    check_cond(got_valid && !got_err && rx_pkt_seq == 8'h11, "LOOP01 RX INFERENCE");

    @(posedge clk);
    wait (tx_pkt_ready);
    tx_pkt_type  = PKT_TYPE_STATUS;
    tx_pkt_seq   = rx_pkt_seq;
    tx_pkt_len   = 16'd0;
    tx_pkt_start = 1'b1;
    @(posedge clk);
    tx_pkt_start = 1'b0;
    capture_uart_bytes(8, 30000, tx_frame);
    dump_frame("LOOP01", tx_frame);
    check_cond(tx_frame.size() == 8 &&
               tx_frame[0] == SYNC_BYTE_0 && tx_frame[1] == SYNC_BYTE_1 &&
               tx_frame[2] == PKT_TYPE_STATUS && tx_frame[3] == 8'h11 &&
               verify_captured_frame(tx_frame),
               "LOOP01 TX echo & CRC");

    // LOOP02: Valid STATUS payload
    clear_err_sticky();
    pay = '{8'hA1, 8'hB2, 8'hC3, 8'hD4};
    fork
      send_frame(SYNC_BYTE_0, SYNC_BYTE_1, PKT_TYPE_STATUS, 8'h22, pay, 4);
      wait_rx_event(16000, got_valid, got_err, err_latched);
    join
    check_cond(got_valid && !got_err && rx_payload_buf.size() == 4 &&
               rx_payload_buf[0] == 8'hA1 && rx_payload_buf[3] == 8'hD4, "LOOP02 RX STATUS payload");

    // LOOP03: Resync after noise
    clear_err_sticky();
    send_uart_byte(8'h00); send_uart_byte(8'hFF);
    pay = new[0];
    fork
      send_frame(SYNC_BYTE_0, SYNC_BYTE_1, PKT_TYPE_INFERENCE, 8'h33, pay, 0);
      wait_rx_event(16000, got_valid, got_err, err_latched);
    join
    check_cond(got_valid && !got_err && rx_pkt_seq == 8'h33, "LOOP03 resync");

    // LOOP04: Corrupted CRC
    clear_err_sticky();
    pay = '{8'h10, 8'h20};
    fork
      send_frame(SYNC_BYTE_0, SYNC_BYTE_1, PKT_TYPE_STATUS, 8'h44, pay, 2, 1'b1);
      wait_rx_event(16000, got_valid, got_err, err_latched);
    join
    check_cond(got_err && (err_latched == ERR_CRC_MISMATCH), "LOOP04 CRC mismatch");

    // LOOP05: Unsupported type
    clear_err_sticky();
    pay = new[0];
    fork
      send_frame(SYNC_BYTE_0, SYNC_BYTE_1, 8'h7F, 8'h55, pay, 0);
      wait_rx_event(12000, got_valid, got_err, err_latched);
    join
    check_cond(got_err && (err_latched == ERR_UNSUPPORTED_TYPE), "LOOP05 unsupported type");

    // LOOP06: Invalid length (listen concurrently while sending header)
    clear_err_sticky();
    fork
      begin
        send_uart_byte(SYNC_BYTE_0); send_uart_byte(SYNC_BYTE_1);
        send_uart_byte(PKT_TYPE_IMAGE); send_uart_byte(8'h66);
        send_uart_byte(8'hFF); send_uart_byte(8'hFF);
      end
      wait_rx_event(12000, got_valid, got_err, err_latched);
    join
    $display("[DBG] LOOP06 got_err=%b err_latched=0x%02h expected=0x%02h",
             got_err, err_latched, ERR_INVALID_LENGTH);
    check_cond(got_err && (err_latched == ERR_INVALID_LENGTH), "LOOP06 invalid length");

    // LOOP07: TX FIFO backpressure
    fifo_drain_en = 1'b0;
    tx_pay_queue.delete();
    tx_pay_queue.push_back(8'h11);
    tx_pay_queue.push_back(8'h22);
    tx_pay_queue.push_back(8'h33);
    tx_pay_queue.push_back(8'h44);
    @(posedge clk);
    wait (tx_pkt_ready);
    tx_pkt_type  = PKT_TYPE_ERROR;
    tx_pkt_seq   = 8'h77;
    tx_pkt_len   = 16'd4;
    tx_pkt_start = 1'b1;
    @(posedge clk);
    tx_pkt_start = 1'b0;
    wait (tx_done);
    repeat (40) @(posedge clk);
    check_cond(!fifo_empty, "LOOP07 FIFO buffered under stall");
    fifo_drain_en = 1'b1;
    capture_uart_bytes(12, 45000, tx_frame);
    dump_frame("LOOP07", tx_frame);
    check_cond(tx_frame.size() == 12 &&
               tx_frame[0] == SYNC_BYTE_0 && tx_frame[1] == SYNC_BYTE_1 &&
               tx_frame[2] == PKT_TYPE_ERROR && tx_frame[3] == 8'h77 &&
               verify_captured_frame(tx_frame),
               "LOOP07 FIFO drained & CRC");

    // LOOP08: Mid-frame reset recovery
    send_uart_byte(SYNC_BYTE_0); send_uart_byte(SYNC_BYTE_1); send_uart_byte(PKT_TYPE_STATUS);
    apply_reset();
    pay = new[0];
    fork
      send_frame(SYNC_BYTE_0, SYNC_BYTE_1, PKT_TYPE_INFERENCE, 8'h88, pay, 0);
      wait_rx_event(12000, got_valid, got_err, err_latched);
    join
    check_cond(got_valid && !got_err && rx_pkt_seq == 8'h88, "LOOP08 reset recovery");

    $display("SUMMARY: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
    if (fail_cnt != 0) $fatal(1, "tb_packet_loopback failed");
    $finish;
  end
endmodule
