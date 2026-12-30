`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_mac;

    localparam int ACT_BITS    = `CNN_ACT_BITS;
    localparam int WEIGHT_BITS = `CNN_WEIGHT_BITS;
    localparam int ACC_BITS    = `CNN_ACC_BITS;
    localparam int FRAC_BITS   = `CNN_FRAC_BITS;

    logic clk = 0;
    logic rst;

    logic                            in_valid;
    logic                            in_ready;
    logic signed [ACT_BITS-1:0]      activation_in;
    logic signed [WEIGHT_BITS-1:0]   weight_in;
    logic                            in_first;
    logic                            in_last;
    logic                            bias_enable;
    logic signed [ACC_BITS-1:0]      bias_in;

    logic                            out_valid;
    logic                            out_ready;
    logic signed [ACC_BITS-1:0]      out_accumulator;
    logic signed [ACT_BITS-1:0]      out_result;
    logic                            out_overflow;

    integer pass_count = 0;
    integer fail_count = 0;

    always #5 clk = ~clk;

    cnn_mac dut (
        .clk             (clk),
        .rst             (rst),
        .in_valid        (in_valid),
        .in_ready        (in_ready),
        .activation_in   (activation_in),
        .weight_in       (weight_in),
        .in_first        (in_first),
        .in_last         (in_last),
        .bias_enable     (bias_enable),
        .bias_in         (bias_in),
        .out_valid       (out_valid),
        .out_ready       (out_ready),
        .out_accumulator (out_accumulator),
        .out_result      (out_result),
        .out_overflow    (out_overflow)
    );

    task automatic check(input string name, input logic condition);
        if (condition) begin
            $display("[PASS] %s", name);
            pass_count++;
        end else begin
            $error("[FAIL] %s", name);
            fail_count++;
        end
    endtask

    task automatic reset_dut;
        @(negedge clk);
        rst           = 1'b1;
        in_valid      = 1'b0;
        activation_in = '0;
        weight_in     = '0;
        in_first      = 1'b0;
        in_last       = 1'b0;
        bias_enable   = 1'b0;
        bias_in       = '0;
        out_ready     = 1'b1;
        repeat (3) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;
        @(posedge clk);
        #1;
    endtask

    task automatic send_tap(
        input integer activation,
        input integer weight,
        input logic   first,
        input logic   last,
        input logic   use_bias,
        input integer bias
    );
        int guard;
        guard = 0;
        @(negedge clk);
        while (!in_ready && (guard < 50)) begin
            @(negedge clk);
            guard++;
        end
        if (!in_ready)
            $fatal(1, "MAC input handshake timeout (in_ready stuck low)");

        activation_in = ACT_BITS'(activation);
        weight_in     = WEIGHT_BITS'(weight);
        in_first      = first;
        in_last       = last;
        bias_enable   = use_bias;
        bias_in       = ACC_BITS'(bias);
        in_valid      = 1'b1;

        @(posedge clk);
        @(negedge clk);
        in_valid      = 1'b0;
        in_first      = 1'b0;
        in_last       = 1'b0;
        bias_enable   = 1'b0;
    endtask

    task automatic wait_result;
        integer timeout_count;
        timeout_count = 0;

        while (!out_valid && (timeout_count < 20)) begin
            @(posedge clk);
            #1;
            timeout_count++;
        end

        if (!out_valid)
            $fatal(1, "MAC output timeout");
    endtask

    task automatic check_result(
        input string  name,
        input integer expected_acc,
        input integer expected_output,
        input logic   expected_overflow
    );
        wait_result();
        check({name, " accumulator"},      out_accumulator === ACC_BITS'(expected_acc));
        check({name, " requantized output"}, out_result      === ACT_BITS'(expected_output));
        check({name, " overflow"},         out_overflow    === expected_overflow);
        // Ensure the accepted beat clears before the next transaction.
        @(posedge clk);
        #1;
    endtask

    integer i;

    initial begin
        rst           = 1'b0;
        in_valid      = 1'b0;
        activation_in = '0;
        weight_in     = '0;
        in_first      = 1'b0;
        in_last       = 1'b0;
        bias_enable   = 1'b0;
        bias_in       = '0;
        out_ready     = 1'b1;

        $display("\n================================");
        $display("CNN MAC UNIT TEST (MAC-01..MAC-16, FRAC_BITS=%0d)", FRAC_BITS);
        $display("================================");

        // MAC-01: Reset
        reset_dut();
        check("MAC-01 Reset clears out_valid",     !out_valid);
        check("MAC-01 Reset clears accumulator", out_accumulator == 0);

        // MAC-02: Positive multiplication
        send_tap(2, 64, 1'b1, 1'b1, 1'b0, 0);
        check_result("MAC-02 Positive multiplication", 128, 1, 1'b0);

        // MAC-03: Negative multiplication
        send_tap(-2, 64, 1'b1, 1'b1, 1'b0, 0);
        check_result("MAC-03 Negative multiplication", -128, -1, 1'b0);

        // MAC-13: Zero multiplication
        send_tap(0, 127, 1'b1, 1'b1, 1'b0, 0);
        check_result("MAC-13 Zero multiplication", 0, 0, 1'b0);

        // MAC-04: Multiple taps (2*3 + 4*5 = 26 -> 0 at FRAC=7)
        send_tap(2, 3, 1'b1, 1'b0, 1'b0, 0);
        send_tap(4, 5, 1'b0, 1'b1, 1'b0, 0);
        check_result("MAC-04 Multiple taps", 26, 0, 1'b0);

        // MAC-05: Bias added once only (on final tap)
        send_tap(2, 3, 1'b1, 1'b0, 1'b1, 100);
        send_tap(4, 5, 1'b0, 1'b1, 1'b1, 100);
        check_result("MAC-05 Bias once only", 126, 1, 1'b0);

        // MAC-14: Single-tap with bias
        send_tap(128, 64, 1'b1, 1'b1, 1'b1, 128);
        check_result("MAC-14 Single-tap bias", 8320, 65, 1'b0);

        // MAC-06: Positive rounding tie away from zero
        send_tap(1, 64, 1'b1, 1'b1, 1'b0, 0);
        check_result("MAC-06 Positive rounding tie", 64, 1, 1'b0);

        // MAC-07: Negative rounding tie away from zero
        send_tap(-1, 64, 1'b1, 1'b1, 1'b0, 0);
        check_result("MAC-07 Negative rounding tie", -64, -1, 1'b0);

        // MAC-08: Quantization overflow without accumulator overflow (2 * 32767 * 127 = 8322818)
        send_tap(32767, 127, 1'b1, 1'b0, 1'b0, 0);
        send_tap(32767, 127, 1'b0, 1'b1, 1'b0, 0);
        check_result("MAC-08 Quantization-only saturation", 8322818, 32767, 1'b1);

        // MAC-09: Positive accumulator overflow (INT32 max)
        for (i = 0; i < 1024; i++)
            send_tap(32767, 127, (i == 0), (i == 1023), 1'b0, 0);
        check_result("MAC-09 Positive accumulator overflow", 32'sh7fffffff, 16'sh7fff, 1'b1);

        // MAC-10: Negative accumulator overflow (INT32 min)
        for (i = 0; i < 1024; i++)
            send_tap(-32768, 127, (i == 0), (i == 1023), 1'b0, 0);
        check_result("MAC-10 Negative accumulator overflow", -32'sh80000000, -16'sh8000, 1'b1);

        // MAC-15: Reset mid-accumulation discards unfinished transaction
        send_tap(32767, 127, 1'b1, 1'b0, 1'b0, 0);
        reset_dut();
        check("MAC-15 Reset mid-accum clears out_valid", !out_valid);

        // MAC-11: Output backpressure (multi-cycle hold)
        @(negedge clk);
        out_ready = 1'b0;
        send_tap(10, 10, 1'b1, 1'b1, 1'b0, 0);
        wait_result();
        check("MAC-11 Output valid under backpressure",  out_valid);
        check("MAC-11 Output remains stable",            out_accumulator == 100);
        check("MAC-11 Input blocked under backpressure", !in_ready);
        repeat (3) begin
            @(posedge clk);
            #1;
            check("MAC-11 Hold across stall cycle", out_valid && (out_accumulator == 100));
        end

        @(negedge clk);
        out_ready = 1'b1;
        @(posedge clk);
        #1;
        check("MAC-11 Output accepted after backpressure", !out_valid);

        // MAC-12: New transaction after completion
        send_tap(2, 64, 1'b1, 1'b1, 1'b0, 0);
        check_result("MAC-12 New transaction after completion", 128, 1, 1'b0);

        $display("\n================================");
        $display("MAC TEST SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("================================");

        if (fail_count != 0)
            $fatal(1, "CNN MAC verification FAILED");

        $display("[SUCCESS] CNN MAC verification PASSED");
        $finish;
    end

endmodule
