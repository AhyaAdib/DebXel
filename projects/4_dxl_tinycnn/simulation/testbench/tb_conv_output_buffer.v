`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_conv_output_buffer;
    // Derive buffer dimensions from the generated config header.
    localparam integer DATA_BITS = `CONVOLUTION_ACCUMULATOR_BITS;

    localparam integer X_BITS =
        (`IMG_WIDTH_INPUT > 1) ? $clog2(`IMG_WIDTH_INPUT) : 1;

    localparam integer Y_BITS =
        (`IMG_HEIGHT_INPUT > 1) ? $clog2(`IMG_HEIGHT_INPUT) : 1;

    localparam integer OUTPUT_WIDTH =
        ((`IMG_WIDTH_INPUT - `CONVOLUTION_KERNEL_WIDTH)
        / `CONVOLUTION_STRIDE) + 1;

    localparam integer OUTPUT_HEIGHT =
        ((`IMG_HEIGHT_INPUT - `CONVOLUTION_KERNEL_HEIGHT)
        / `CONVOLUTION_STRIDE) + 1;

    localparam integer FIFO_DEPTH = OUTPUT_WIDTH * OUTPUT_HEIGHT;

    localparam integer PACKET_BITS = DATA_BITS + 1 + X_BITS + Y_BITS;
    localparam integer TOTAL_TESTS = 14;

    // Scoreboard ring buffer sized above the maximum in-flight/wraparound span.
    localparam integer SB_DEPTH = (FIFO_DEPTH * 4) + 64;

    // DUT ports.
    reg clk;
    reg rst;

    reg                          in_valid;
    wire                         in_ready;
    reg  signed [DATA_BITS-1:0]  in_result;
    reg                          in_overflow;
    reg  [X_BITS-1:0]            in_x;
    reg  [Y_BITS-1:0]            in_y;

    wire                         out_valid;
    reg                          out_ready;
    wire signed [DATA_BITS-1:0]  out_result;
    wire                         out_overflow;
    wire [X_BITS-1:0]            out_x;
    wire [Y_BITS-1:0]            out_y;

    wire                         full;
    wire                         empty;

    // Testbench bookkeeping.
    integer errors;
    integer completed_tests;

    integer sb_head;
    integer sb_tail;
    integer sb_count;

    integer i;
    integer seed;
    integer random_value;

    reg [PACKET_BITS-1:0] expected_queue [0:SB_DEPTH-1];
    reg [PACKET_BITS-1:0] expected_packet;
    reg [PACKET_BITS-1:0] actual_packet;

    conv_output_buffer dut (
        .clk          (clk),
        .rst          (rst),

        .in_valid     (in_valid),
        .in_ready     (in_ready),
        .in_result    (in_result),
        .in_overflow  (in_overflow),
        .in_x         (in_x),
        .in_y         (in_y),

        .out_valid    (out_valid),
        .out_ready    (out_ready),
        .out_result   (out_result),
        .out_overflow (out_overflow),
        .out_x        (out_x),
        .out_y        (out_y),

        .full         (full),
        .empty        (empty)
    );

    initial begin
        clk = 1'b0;
        forever #5 clk = ~clk;
    end

    // Pack deterministic test payloads matching the output buffer layout.
    function [PACKET_BITS-1:0] make_packet;
        input integer value;
        reg signed [DATA_BITS-1:0] result_value;
        reg                        overflow_value;
        reg [X_BITS-1:0]           x_value;
        reg [Y_BITS-1:0]           y_value;
        begin
            result_value   = value * 17 - 100;
            overflow_value = value % 2;
            x_value        = value % OUTPUT_WIDTH;
            y_value        = (value / OUTPUT_WIDTH) % OUTPUT_HEIGHT;

            make_packet = {
                result_value,
                overflow_value,
                x_value,
                y_value
            };
        end
    endfunction

    task scoreboard_clear;
        begin
            sb_head  = 0;
            sb_tail  = 0;
            sb_count = 0;
        end
    endtask

    task scoreboard_push;
        input [PACKET_BITS-1:0] packet;
        begin
            if (sb_count >= SB_DEPTH) begin
                $display("[FAIL] Scoreboard overflow");
                errors = errors + 1;
            end else begin
                expected_queue[sb_tail] = packet;
                sb_tail  = (sb_tail + 1) % SB_DEPTH;
                sb_count = sb_count + 1;
            end
        end
    endtask

    task scoreboard_pop;
        begin
            if (sb_count == 0) begin
                $display("[FAIL] Scoreboard underflow");
                errors = errors + 1;
            end else begin
                expected_packet = expected_queue[sb_head];
                actual_packet   = {
                    out_result,
                    out_overflow,
                    out_x,
                    out_y
                };

                if (actual_packet !== expected_packet) begin
                    $display("[FAIL] Packet mismatch");
                    $display("Expected: %h", expected_packet);
                    $display("Actual  : %h", actual_packet);
                    errors = errors + 1;
                end

                sb_head  = (sb_head + 1) % SB_DEPTH;
                sb_count = sb_count - 1;
            end
        end
    endtask

    task push_packet;
        input integer value;
        reg [PACKET_BITS-1:0] packet;
        begin
            packet = make_packet(value);

            @(negedge clk);
            in_valid    = 1'b1;
            in_result   = packet[PACKET_BITS-1 : PACKET_BITS-DATA_BITS];
            in_overflow = packet[Y_BITS+X_BITS];
            in_x        = packet[Y_BITS+X_BITS-1 : Y_BITS];
            in_y        = packet[Y_BITS-1 : 0];

            while (!in_ready)
                @(negedge clk);

            @(posedge clk);
            scoreboard_push(packet);

            @(negedge clk);
            in_valid = 1'b0;
        end
    endtask

    task pop_packet;
        begin
            @(negedge clk);
            while (!out_valid)
                @(negedge clk);

            scoreboard_pop();
            out_ready = 1'b1;

            @(posedge clk);
            @(negedge clk);
            out_ready = 1'b0;
        end
    endtask

    task drain_fifo;
        begin
            while (!empty)
                pop_packet();
        end
    endtask

    task apply_reset;
        begin
            @(negedge clk);
            rst       = 1'b1;
            in_valid  = 1'b0;
            out_ready = 1'b0;

            repeat (3)
                @(posedge clk);

            @(negedge clk);
            rst = 1'b0;
            scoreboard_clear();
        end
    endtask

    task simultaneous_transfer;
        input integer value;
        reg [PACKET_BITS-1:0] new_packet;
        begin
            new_packet = make_packet(value);

            @(negedge clk);
            if (empty || full) begin
                $display("[FAIL] Invalid simultaneous-transfer setup");
                errors = errors + 1;
            end else begin
                scoreboard_pop();

                in_valid    = 1'b1;
                out_ready   = 1'b1;
                in_result   = new_packet[PACKET_BITS-1 : PACKET_BITS-DATA_BITS];
                in_overflow = new_packet[Y_BITS+X_BITS];
                in_x        = new_packet[Y_BITS+X_BITS-1 : Y_BITS];
                in_y        = new_packet[Y_BITS-1 : 0];

                if (!in_ready || !out_valid) begin
                    $display("[FAIL] Simultaneous handshake unavailable");
                    errors = errors + 1;
                end

                @(posedge clk);
                scoreboard_push(new_packet);

                @(negedge clk);
                in_valid  = 1'b0;
                out_ready = 1'b0;
            end
        end
    endtask

    initial begin
        errors          = 0;
        completed_tests = 0;

        rst         = 1'b0;
        in_valid    = 1'b0;
        out_ready   = 1'b0;
        in_result   = 0;
        in_overflow = 1'b0;
        in_x        = 0;
        in_y        = 0;

        seed = 32'h12345678;
        scoreboard_clear();

        $display("");
        $display("========================================");
        $display("       CONV OUTPUT BUFFER TESTBENCH");
        $display("========================================");
        $display("Image       : %0d x %0d", `IMG_WIDTH_INPUT, `IMG_HEIGHT_INPUT);
        $display("Output      : %0d x %0d", OUTPUT_WIDTH, OUTPUT_HEIGHT);
        $display("FIFO depth  : %0d", FIFO_DEPTH);
        $display("Packet bits : %0d", PACKET_BITS);

        // TC01: Reset state.
        $display("\nTC01: Reset behavior");
        apply_reset();
        if (!empty || full || out_valid) begin
            $display("[FAIL] Reset state incorrect");
            errors = errors + 1;
        end else begin
            $display("[PASS] Reset state");
        end
        completed_tests = completed_tests + 1;

        // TC02: Initial empty handshake.
        $display("\nTC02: Initial empty state");
        if (empty && !full && !out_valid && in_ready)
            $display("[PASS] Empty state verified");
        else begin
            $display("[FAIL] Empty state incorrect");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC03: Single write.
        $display("\nTC03: Single packet write");
        push_packet(1);
        if (!empty && out_valid)
            $display("[PASS] Packet accepted");
        else begin
            $display("[FAIL] Write failed");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC04: Single read.
        $display("\nTC04: Single packet read");
        pop_packet();
        if (empty && !out_valid)
            $display("[PASS] Packet read correctly");
        else begin
            $display("[FAIL] FIFO not empty after read");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC05: FIFO ordering across a small burst.
        $display("\nTC05: FIFO ordering");
        for (i = 10; i < 20; i = i + 1)
            push_packet(i);
        drain_fifo();
        if (sb_count == 0)
            $display("[PASS] FIFO ordering verified");
        else begin
            $display("[FAIL] FIFO ordering incomplete");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC06: Partial occupancy.
        $display("\nTC06: Partial occupancy");
        for (i = 0; i < FIFO_DEPTH/2; i = i + 1)
            push_packet(i + 100);
        if (!empty && !full)
            $display("[PASS] Partial occupancy");
        else begin
            $display("[FAIL] Partial occupancy incorrect");
            errors = errors + 1;
        end
        drain_fifo();
        completed_tests = completed_tests + 1;

        // TC07: Hold output under backpressure.
        $display("\nTC07: Output backpressure");
        push_packet(200);
        @(negedge clk);
        out_ready = 1'b0;
        repeat (10) begin
            @(posedge clk);
            if (!out_valid) begin
                $display("[FAIL] Valid lost under backpressure");
                errors = errors + 1;
            end
            if ({out_result, out_overflow, out_x, out_y} !== expected_queue[sb_head]) begin
                $display("[FAIL] Output changed under backpressure");
                errors = errors + 1;
            end
        end
        @(negedge clk);
        out_ready = 1'b0;
        $display("[PASS] Output stable under backpressure");
        pop_packet();
        completed_tests = completed_tests + 1;

        // TC08: Fill to capacity.
        $display("\nTC08: FIFO full condition");
        for (i = 0; i < FIFO_DEPTH; i = i + 1)
            push_packet(i + 300);
        if (full && !in_ready && out_valid)
            $display("[PASS] FIFO reached full");
        else begin
            $display("[FAIL] FIFO full condition incorrect");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC09: Reject extra writes while full.
        $display("\nTC09: Write while full");
        @(negedge clk);
        in_valid    = 1'b1;
        in_result   = 123;
        in_overflow = 1'b0;
        in_x        = 0;
        in_y        = 0;
        repeat (3) begin
            @(posedge clk);
            if (in_ready) begin
                $display("[FAIL] FIFO accepted data while full");
                errors = errors + 1;
            end
        end
        @(negedge clk);
        in_valid = 1'b0;
        if (full)
            $display("[PASS] Additional write rejected");
        completed_tests = completed_tests + 1;

        // TC10: Drain full buffer.
        $display("\nTC10: FIFO drain");
        drain_fifo();
        if (empty && !full)
            $display("[PASS] Full FIFO drained correctly");
        else begin
            $display("[FAIL] Drain failed");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC11: Simultaneous read and write.
        $display("\nTC11: Simultaneous read/write");
        push_packet(500);
        push_packet(501);
        simultaneous_transfer(502);
        drain_fifo();
        if (empty && (sb_count == 0))
            $display("[PASS] Simultaneous transfer");
        else begin
            $display("[FAIL] Simultaneous transfer");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC12: Multi-wrap pointer behavior.
        $display("\nTC12: Pointer wraparound");
        for (i = 0; i < (FIFO_DEPTH * 3); i = i + 1) begin
            push_packet(i + 600);
            pop_packet();
        end
        if (empty && (sb_count == 0))
            $display("[PASS] Pointer wraparound");
        else begin
            $display("[FAIL] Pointer wraparound");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC13: Mid-operation reset.
        $display("\nTC13: Mid-operation reset");
        push_packet(800);
        push_packet(801);
        apply_reset();
        if (empty && !full && !out_valid && (sb_count == 0))
            $display("[PASS] Reset cleared FIFO");
        else begin
            $display("[FAIL] Reset failed");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        // TC14: Randomized push/pop traffic.
        $display("\nTC14: Randomized traffic");
        for (i = 0; i < 300; i = i + 1) begin
            random_value = $random(seed);
            if ((random_value & 3) != 0)
                push_packet(i + 1000);
            if (!empty && ((random_value & 7) < 5))
                pop_packet();
        end
        drain_fifo();
        if (empty && (sb_count == 0))
            $display("[PASS] Randomized traffic");
        else begin
            $display("[FAIL] Randomized traffic");
            errors = errors + 1;
        end
        completed_tests = completed_tests + 1;

        $display("");
        $display("========================================");
        $display("             TEST SUMMARY");
        $display("========================================");
        $display("Total tests : %0d", completed_tests);
        $display("Errors      : %0d", errors);
        if (errors == 0 && completed_tests == TOTAL_TESTS)
            $display("RESULT      : ALL TESTS PASSED");
        else
            $display("RESULT      : TEST FAILED");
        $display("========================================");

        $finish;
    end

    initial begin
        #100000000;
        $display("[FATAL] Simulation timeout");
        $finish;
    end

endmodule
