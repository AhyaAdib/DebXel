`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_conv_mac;
    localparam integer MAIN_PIXEL_BITS = `IMG_PIXEL_BITS;
    localparam integer MAIN_COEFF_BITS = `CONVOLUTION_COEFF_BITS;
    localparam integer MAIN_ACC_BITS   = `CONVOLUTION_ACCUMULATOR_BITS;

    localparam integer MAIN_PROD_BITS  = (MAIN_PIXEL_BITS + 1) + (MAIN_COEFF_BITS + 1);
    localparam integer OVF_ACC_BITS    = 16;
    localparam integer OVF_PROD_BITS   = (MAIN_PIXEL_BITS + 1) + (MAIN_COEFF_BITS + 1);
    localparam integer REF_BITS        = 64;
    localparam integer TIMEOUT_CYCLES  = 200;

    reg clk;
    reg rst;

    // Main DUT: project accumulator width
    reg                                     m_in_valid;
    wire                                    m_in_ready;
    reg  [MAIN_PIXEL_BITS-1:0]              m_in_pixel;
    reg  signed [MAIN_COEFF_BITS-1:0]       m_in_coeff;
    reg                                     m_in_first;
    reg                                     m_in_last;

    wire                                    m_out_valid;
    reg                                     m_out_ready;
    wire signed [MAIN_ACC_BITS-1:0]         m_out_result;
    wire                                    m_out_overflow;

    // Overflow DUT: reduced accumulator width
    reg                                     o_in_valid;
    wire                                    o_in_ready;
    reg  [MAIN_PIXEL_BITS-1:0]              o_in_pixel;
    reg  signed [MAIN_COEFF_BITS-1:0]       o_in_coeff;
    reg                                     o_in_first;
    reg                                     o_in_last;

    wire                                    o_out_valid;
    reg                                     o_out_ready;
    wire signed [OVF_ACC_BITS-1:0]          o_out_result;
    wire                                    o_out_overflow;

    integer test_count;
    integer error_count;
    integer tc05_err;

    reg signed [REF_BITS-1:0] m_ref_sum;
    reg                       m_ref_overflow;

    reg signed [REF_BITS-1:0] o_ref_sum;
    reg                       o_ref_overflow;

    // DUT instances
    conv_mac #(
        .PIXEL_BITS (MAIN_PIXEL_BITS),
        .COEFF_BITS (MAIN_COEFF_BITS),
        .ACC_BITS   (MAIN_ACC_BITS)
    ) dut_main (
        .clk         (clk),
        .rst         (rst),

        .in_valid    (m_in_valid),
        .in_ready    (m_in_ready),
        .in_pixel    (m_in_pixel),
        .in_coeff    (m_in_coeff),
        .in_first    (m_in_first),
        .in_last     (m_in_last),

        .out_valid   (m_out_valid),
        .out_ready   (m_out_ready),
        .out_result  (m_out_result),
        .out_overflow(m_out_overflow)
    );

    conv_mac #(
        .PIXEL_BITS (MAIN_PIXEL_BITS),
        .COEFF_BITS (MAIN_COEFF_BITS),
        .ACC_BITS   (OVF_ACC_BITS)
    ) dut_overflow (
        .clk         (clk),
        .rst         (rst),

        .in_valid    (o_in_valid),
        .in_ready    (o_in_ready),
        .in_pixel    (o_in_pixel),
        .in_coeff    (o_in_coeff),
        .in_first    (o_in_first),
        .in_last     (o_in_last),

        .out_valid   (o_out_valid),
        .out_ready   (o_out_ready),
        .out_result  (o_out_result),
        .out_overflow(o_out_overflow)
    );

    // Clock (100 MHz simulated)
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Helper: signed overflow check for arbitrary ACC_BITS <= 63
    function automatic integer is_signed_overflow;
        input signed [REF_BITS-1:0] val;
        input integer               bits;
        reg signed [REF_BITS-1:0] max_val;
        reg signed [REF_BITS-1:0] min_val;
        begin
            max_val = (64'sd1 << (bits - 1)) - 64'sd1;
            min_val = -(64'sd1 << (bits - 1));
            is_signed_overflow = (val > max_val) || (val < min_val);
        end
    endfunction

    // Main DUT reference model & stimulus
    task automatic main_send;
        input integer pixel;
        input integer coeff;
        input         first;
        input         last;
        reg signed [MAIN_PROD_BITS-1:0] product;
        begin
            product = $signed(pixel) * $signed(coeff);

            if (first) begin
                m_ref_sum      = product;
                m_ref_overflow = 1'b0;
            end else begin
                m_ref_sum = m_ref_sum + product;
            end

            if (is_signed_overflow(m_ref_sum, MAIN_ACC_BITS))
                m_ref_overflow = 1'b1;

            @(negedge clk);
            m_in_valid = 1'b1;
            m_in_pixel = pixel;
            m_in_coeff = coeff;
            m_in_first = first;
            m_in_last  = last;

            while (m_in_ready !== 1'b1)
                @(negedge clk);

            @(posedge clk);
            #1;
            m_in_valid = 1'b0;
            m_in_first = 1'b0;
            m_in_last  = 1'b0;
        end
    endtask

    task automatic main_check_output;
        integer wait_cycles;
        reg timed_out;
        reg signed [MAIN_ACC_BITS-1:0] expected_res;
        begin
            wait_cycles = 0;
            timed_out   = 1'b0;

            while ((m_out_valid !== 1'b1) && !timed_out) begin
                @(negedge clk);
                #1;
                wait_cycles = wait_cycles + 1;
                if (wait_cycles >= TIMEOUT_CYCLES) begin
                    $display("[FAIL] Main output timeout waiting for out_valid");
                    error_count = error_count + 1;
                    test_count  = test_count + 1;
                    timed_out   = 1'b1;
                end
            end

            if (!timed_out) begin
                expected_res = m_ref_sum[MAIN_ACC_BITS-1:0];

                $display("[DBG] t=%0t tc=%0d sum=%0d exp_res=%0d act_res=%0d ref_ovf=%b dut_ovf=%b",
                         $time, test_count, m_ref_sum, expected_res, m_out_result,
                         m_ref_overflow, m_out_overflow);

                if (m_out_result !== expected_res) begin
                    $display("[FAIL] Main result mismatch. Expected=%0d Actual=%0d",
                             expected_res, m_out_result);
                    error_count = error_count + 1;
                end

                if (m_out_overflow !== m_ref_overflow) begin
                    $display("[FAIL] Main overflow mismatch. Expected=%b Actual=%b",
                             m_ref_overflow, m_out_overflow);
                    error_count = error_count + 1;
                end

                if ((m_out_result === expected_res) &&
                    (m_out_overflow === m_ref_overflow)) begin
                    $display("[PASS] Main result=%0d Overflow=%b",
                             m_out_result, m_out_overflow);
                end

                test_count = test_count + 1;

                // Consume output
                @(posedge clk);
                #1;
            end
        end
    endtask

    // Reduced-width overflow reference model & stimulus
    task automatic overflow_send;
        input integer pixel;
        input integer coeff;
        input         first;
        input         last;
        reg signed [OVF_PROD_BITS-1:0] product;
        begin
            product = $signed(pixel) * $signed(coeff);

            if (first) begin
                o_ref_sum      = product;
                o_ref_overflow = 1'b0;
            end else begin
                o_ref_sum = o_ref_sum + product;
            end

            if (is_signed_overflow(o_ref_sum, OVF_ACC_BITS))
                o_ref_overflow = 1'b1;

            @(negedge clk);
            o_in_valid = 1'b1;
            o_in_pixel = pixel;
            o_in_coeff = coeff;
            o_in_first = first;
            o_in_last  = last;

            while (o_in_ready !== 1'b1)
                @(negedge clk);

            @(posedge clk);
            #1;
            o_in_valid = 1'b0;
            o_in_first = 1'b0;
            o_in_last  = 1'b0;
        end
    endtask

    task automatic overflow_check_output;
        integer wait_cycles;
        reg timed_out;
        reg signed [OVF_ACC_BITS-1:0] expected_res;
        begin
            wait_cycles = 0;
            timed_out   = 1'b0;

            while ((o_out_valid !== 1'b1) && !timed_out) begin
                @(negedge clk);
                #1;
                wait_cycles = wait_cycles + 1;
                if (wait_cycles >= TIMEOUT_CYCLES) begin
                    $display("[FAIL] Overflow DUT timeout waiting for out_valid");
                    error_count = error_count + 1;
                    test_count  = test_count + 1;
                    timed_out   = 1'b1;
                end
            end

            if (!timed_out) begin
                expected_res = o_ref_sum[OVF_ACC_BITS-1:0];

                $display("[DBG] t=%0t tc=%0d sum=%0d exp_res=%0d act_res=%0d ref_ovf=%b dut_ovf=%b",
                         $time, test_count, o_ref_sum, expected_res, o_out_result,
                         o_ref_overflow, o_out_overflow);

                if (o_out_result !== expected_res) begin
                    $display("[FAIL] Overflow DUT result mismatch. Expected=%0d Actual=%0d",
                             expected_res, o_out_result);
                    error_count = error_count + 1;
                end

                if (o_out_overflow !== o_ref_overflow) begin
                    $display("[FAIL] Overflow flag mismatch. Expected=%b Actual=%b",
                             o_ref_overflow, o_out_overflow);
                    error_count = error_count + 1;
                end

                if ((o_out_result === expected_res) &&
                    (o_out_overflow === o_ref_overflow)) begin
                    $display("[PASS] Overflow DUT result=%0d Overflow=%b",
                             o_out_result, o_out_overflow);
                end

                test_count = test_count + 1;

                @(posedge clk);
                #1;
            end
        end
    endtask

    task automatic reset_duts;
        begin
            rst = 1'b1;

            m_in_valid  = 1'b0;
            m_in_pixel  = 0;
            m_in_coeff  = 0;
            m_in_first  = 1'b0;
            m_in_last   = 1'b0;
            m_out_ready = 1'b1;

            o_in_valid  = 1'b0;
            o_in_pixel  = 0;
            o_in_coeff  = 0;
            o_in_first  = 1'b0;
            o_in_last   = 1'b0;
            o_out_ready = 1'b1;

            m_ref_sum      = 0;
            m_ref_overflow = 0;
            o_ref_sum      = 0;
            o_ref_overflow = 0;

            repeat (3) @(posedge clk);
            #1;
            rst = 1'b0;
            @(negedge clk);
        end
    endtask

    initial begin
        test_count  = 0;
        error_count = 0;

        reset_duts();

        $display("");
        $display("========================================");
        $display("        CONV MAC TESTBENCH");
        $display("========================================");

        // TC01: Positive multiplication
        $display("\nTC01: Positive multiplication");
        main_send(10, 3, 1'b1, 1'b1);
        main_check_output();

        // TC02: Negative coefficient
        $display("\nTC02: Negative coefficient");
        main_send(20, -4, 1'b1, 1'b1);
        main_check_output();

        // TC03: Multi-beat accumulation
        $display("\nTC03: Multi-beat accumulation");
        main_send(10,  2, 1'b1, 1'b0);
        main_send(5,  -3, 1'b0, 1'b0);
        main_send(2,   7, 1'b0, 1'b1);
        main_check_output();

        // TC04: in_first discards previous accumulator
        $display("\nTC04: First-beat accumulator reset");
        main_send(9, 9, 1'b1, 1'b0);
        main_send(3, 4, 1'b1, 1'b1);
        main_check_output();

        // TC05: Output backpressure
        $display("\nTC05: Output backpressure");
        main_send(12, 4, 1'b1, 1'b1);

        m_out_ready = 1'b0;
        tc05_err    = 0;

        repeat (3) begin
            @(posedge clk);
            #1;

            if (m_out_valid !== 1'b1) begin
                $display("[FAIL] out_valid dropped during backpressure");
                tc05_err = tc05_err + 1;
            end

            if (m_out_result !== m_ref_sum[MAIN_ACC_BITS-1:0]) begin
                $display("[FAIL] Output changed during backpressure");
                tc05_err = tc05_err + 1;
            end

            if (m_in_ready !== 1'b0) begin
                $display("[FAIL] in_ready should be low during backpressure");
                tc05_err = tc05_err + 1;
            end
        end

        if (tc05_err == 0)
            $display("[PASS] Output held stable under backpressure");
        else
            error_count = error_count + tc05_err;

        test_count = test_count + 1;

        // Release backpressure
        @(negedge clk);
        m_out_ready = 1'b1;
        @(posedge clk);
        #1;

        if (m_out_valid !== 1'b0) begin
            $display("[FAIL] Output was not consumed");
            error_count = error_count + 1;
        end

        // TC06: Positive accumulator overflow (reduced width)
        $display("\nTC06: Positive accumulator overflow");
        overflow_send(255, 127, 1'b1, 1'b0);
        overflow_send(255, 127, 1'b0, 1'b1);
        overflow_check_output();

        // TC07: Negative accumulator overflow (reduced width)
        $display("\nTC07: Negative accumulator overflow");
        overflow_send(255, -128, 1'b1, 1'b0);
        overflow_send(255, -128, 1'b0, 1'b1);
        overflow_check_output();

        // TC08: Back-to-back windows
        $display("\nTC08: Back-to-back windows");
        main_send(4, 5, 1'b1, 1'b1);
        main_check_output();
        main_send(6, -2, 1'b1, 1'b1);
        main_check_output();

        // TC09: Single-beat zero-pixel edge case
        $display("\nTC09: Single-beat zero pixel");
        main_send(0, -128, 1'b1, 1'b1);
        main_check_output();

        // TC10: Sticky overflow recovery check
        $display("\nTC10: Sticky overflow recovery check");
        overflow_send(255, 127, 1'b1, 1'b0);
        overflow_send(255, -127, 1'b0, 1'b1);
        overflow_check_output();

        // TC11: Mid-window reset
        $display("\nTC11: Mid-window reset");
        main_send(100, 100, 1'b1, 1'b0);
        reset_duts();
        main_send(2, 3, 1'b1, 1'b1);
        main_check_output();

        // Final report
        $display("");
        $display("========================================");
        $display("              TEST SUMMARY");
        $display("========================================");
        $display("Total tests : %0d", test_count);
        $display("Errors      : %0d", error_count);

        if (error_count == 0)
            $display("RESULT      : ALL TESTS PASSED");
        else
            $display("RESULT      : TESTS FAILED");

        $display("========================================");

        $finish;
    end
endmodule
