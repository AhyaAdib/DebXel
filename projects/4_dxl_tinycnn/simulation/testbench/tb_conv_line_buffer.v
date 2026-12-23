`timescale 1ns / 1ps

`include "dxl_tinycnn_config.vh"


// ============================================================
// Parameterized test case
// ============================================================

module tb_conv_line_buffer_case #(
    parameter integer IMG_WIDTH     = 5,
    parameter integer IMG_HEIGHT    = 4,
    parameter integer PIXEL_BITS    = 8,
    parameter integer KERNEL_WIDTH  = 3,
    parameter integer KERNEL_HEIGHT = 2,
    parameter integer STRIDE        = 1,
    parameter integer NUM_FRAMES    = 2,
    parameter integer TEST_ID       = 1
)(
    output reg done
);

    // --------------------------------------------------------
    // Derived parameters
    // --------------------------------------------------------

    localparam integer X_BITS =
        (IMG_WIDTH > 1) ? $clog2(IMG_WIDTH) : 1;

    localparam integer Y_BITS =
        (IMG_HEIGHT > 1) ? $clog2(IMG_HEIGHT) : 1;

    localparam integer OUTPUT_WIDTH =
        ((IMG_WIDTH - KERNEL_WIDTH) / STRIDE) + 1;

    localparam integer OUTPUT_HEIGHT =
        ((IMG_HEIGHT - KERNEL_HEIGHT) / STRIDE) + 1;

    localparam integer WINDOWS_PER_FRAME =
        OUTPUT_WIDTH * OUTPUT_HEIGHT;

    localparam integer TOTAL_WINDOWS =
        WINDOWS_PER_FRAME * NUM_FRAMES;


    // --------------------------------------------------------
    // DUT signals
    // --------------------------------------------------------

    reg clk;
    reg rst;

    reg in_valid;
    wire in_ready;
    reg [PIXEL_BITS-1:0] in_pixel;

    wire out_valid;
    reg out_ready;

    wire [
        (KERNEL_WIDTH * KERNEL_HEIGHT * PIXEL_BITS)-1:0
    ] out_window;

    wire [X_BITS-1:0] out_x;
    wire [Y_BITS-1:0] out_y;


    // --------------------------------------------------------
    // Scoreboard variables
    // --------------------------------------------------------

    integer received_count;
    integer frame_window_idx;

    integer expected_x;
    integer expected_y;
    integer expected_frame;

    integer r;
    integer c;

    reg [PIXEL_BITS-1:0] expected_pixel;
    reg [PIXEL_BITS-1:0] actual_pixel;


    // --------------------------------------------------------
    // Backpressure variables
    // --------------------------------------------------------

    integer cycle_count;

    reg previous_stall;

    reg [
        (KERNEL_WIDTH * KERNEL_HEIGHT * PIXEL_BITS)-1:0
    ] previous_window;

    reg [X_BITS-1:0] previous_x;
    reg [Y_BITS-1:0] previous_y;


    // --------------------------------------------------------
    // Pixel generation
    //
    // Each frame has different pixel values.
    // This helps detect stale data between frames.
    // --------------------------------------------------------

    function [PIXEL_BITS-1:0] pixel_value;
        input integer frame_idx;
        input integer x;
        input integer y;

        integer value;

        begin
            value = (frame_idx * IMG_WIDTH * IMG_HEIGHT)
                  + (y * IMG_WIDTH)
                  + x
                  + 1;

            pixel_value = value[PIXEL_BITS-1:0];
        end
    endfunction


    // --------------------------------------------------------
    // Clock generation
    // 10 ns period = 100 MHz simulation clock
    // --------------------------------------------------------

    initial begin
        clk = 1'b0;
    end

    always #5 clk = ~clk;


    // --------------------------------------------------------
    // DUT instantiation
    // --------------------------------------------------------

    conv_line_buffer #(
        .IMG_WIDTH     (IMG_WIDTH),
        .IMG_HEIGHT    (IMG_HEIGHT),
        .PIXEL_BITS    (PIXEL_BITS),
        .KERNEL_WIDTH  (KERNEL_WIDTH),
        .KERNEL_HEIGHT (KERNEL_HEIGHT),
        .STRIDE        (STRIDE)
    ) dut (
        .clk        (clk),
        .rst        (rst),

        .in_valid   (in_valid),
        .in_ready   (in_ready),
        .in_pixel   (in_pixel),

        .out_valid  (out_valid),
        .out_ready  (out_ready),

        .out_window (out_window),
        .out_x      (out_x),
        .out_y      (out_y)
    );


    // --------------------------------------------------------
    // Input driver
    //
    // Drives one pixel using ready/valid handshake.
    // Input is held stable until a rising-edge handshake.
    // --------------------------------------------------------

    task send_pixel;
        input integer frame_idx;
        input integer x;
        input integer y;

        reg accepted;

        begin
            @(negedge clk);

            in_pixel = pixel_value(frame_idx, x, y);
            in_valid = 1'b1;

            accepted = 1'b0;
            while (!accepted) begin
                @(posedge clk);

                if (in_ready === 1'b1)
                    accepted = 1'b1;
            end

            @(negedge clk);
            in_valid = 1'b0;
        end
    endtask


    // --------------------------------------------------------
    // Output scoreboard
    //
    // Checks:
    // 1. Output stability during backpressure.
    // 2. Output coordinates.
    // 3. Output window pixel values.
    // 4. Unexpected extra output windows.
    //
    // Window packing convention:
    // Pixel (row, column) is located at:
    // ((row * KERNEL_WIDTH + column) * PIXEL_BITS)
    //
    // The first pixel is stored in the least-significant bits.
    // --------------------------------------------------------

    always @(posedge clk) begin

        if (rst) begin
            previous_stall = 1'b0;
        end

        else begin

            // -----------------------------------------------
            // Check output stability after a stalled cycle
            // -----------------------------------------------

            if (previous_stall) begin

                if (out_valid !== 1'b1) begin
                    $display(
                        "TC%02d FAIL: out_valid dropped during stall",
                        TEST_ID
                    );
                    $fatal(1);
                end

                if (
                    (out_window !== previous_window) ||
                    (out_x      !== previous_x)      ||
                    (out_y      !== previous_y)
                ) begin
                    $display(
                        "TC%02d FAIL: output changed during stall",
                        TEST_ID
                    );
                    $fatal(1);
                end
            end


            // -----------------------------------------------
            // Remember current stalled output
            // -----------------------------------------------

            previous_stall = (out_valid === 1'b1) &&
                             (out_ready === 1'b0);

            if (previous_stall) begin
                previous_window = out_window;
                previous_x      = out_x;
                previous_y      = out_y;
            end


            // -----------------------------------------------
            // Check accepted output window
            // -----------------------------------------------

            if (
                (out_valid === 1'b1) &&
                (out_ready === 1'b1)
            ) begin

                // Check for unexpected extra output.
                if (received_count >= TOTAL_WINDOWS) begin
                    $display(
                        "TC%02d FAIL: unexpected extra output window",
                        TEST_ID
                    );
                    $fatal(1);
                end


                // Determine expected frame and window index.
                expected_frame = received_count / WINDOWS_PER_FRAME;

                frame_window_idx =
                    received_count % WINDOWS_PER_FRAME;


                // Convert linear window index into coordinates.
                expected_x = frame_window_idx % OUTPUT_WIDTH;
                expected_y = frame_window_idx / OUTPUT_WIDTH;


                // -------------------------------------------
                // Coordinate checking
                // -------------------------------------------

                if (
                    (out_x !== expected_x) ||
                    (out_y !== expected_y)
                ) begin
                    $display(
                        "TC%02d FAIL: coordinate mismatch",
                        TEST_ID
                    );
                    $display(
                        "Frame=%0d Window=%0d",
                        expected_frame,
                        frame_window_idx
                    );
                    $display(
                        "Expected x=%0d y=%0d",
                        expected_x,
                        expected_y
                    );
                    $display(
                        "Actual   x=%0d y=%0d",
                        out_x,
                        out_y
                    );
                    $fatal(1);
                end


                // -------------------------------------------
                // Window pixel checking
                // -------------------------------------------

                for (r = 0; r < KERNEL_HEIGHT; r = r + 1) begin

                    for (c = 0; c < KERNEL_WIDTH; c = c + 1) begin

                        expected_pixel = pixel_value(
                            expected_frame,
                            (expected_x * STRIDE) + c,
                            (expected_y * STRIDE) + r
                        );

                        actual_pixel = out_window[
                            ((r * KERNEL_WIDTH + c) * PIXEL_BITS)
                            +: PIXEL_BITS
                        ];

                        if (actual_pixel !== expected_pixel) begin
                            $display(
                                "TC%02d FAIL: pixel mismatch",
                                TEST_ID
                            );
                            $display(
                                "Frame=%0d Window=%0d",
                                expected_frame,
                                frame_window_idx
                            );
                            $display(
                                "Window coordinate: x=%0d y=%0d",
                                expected_x,
                                expected_y
                            );
                            $display(
                                "Kernel row=%0d column=%0d",
                                r,
                                c
                            );
                            $display(
                                "Expected pixel=%0d Actual pixel=%0d",
                                expected_pixel,
                                actual_pixel
                            );
                            $fatal(1);
                        end

                    end
                end


                // All checks passed for this window.
                received_count = received_count + 1;

                $display(
                    "TC%02d PASS: Frame=%0d Window=%0d x=%0d y=%0d",
                    TEST_ID,
                    expected_frame,
                    frame_window_idx,
                    expected_x,
                    expected_y
                );

            end
        end
    end


    // --------------------------------------------------------
    // Backpressure generation
    //
    // Ready is periodically deasserted to test output stalls.
    // Pattern:
    // cycle_count modulo 5 = 1 or 2 -> not ready
    // Otherwise                         -> ready
    // --------------------------------------------------------

    always @(negedge clk) begin

        if (rst) begin
            cycle_count = 0;
            out_ready   = 1'b0;
        end

        else begin

            cycle_count = cycle_count + 1;

            if (
                (cycle_count % 5 == 1) ||
                (cycle_count % 5 == 2)
            ) begin
                out_ready = 1'b0;
            end

            else begin
                out_ready = 1'b1;
            end

        end
    end


    // --------------------------------------------------------
    // Test sequence
    // --------------------------------------------------------

    integer f;
    integer y;
    integer x;

    initial begin

        // Initialize testbench signals.
        rst          = 1'b1;
        in_valid     = 1'b0;
        in_pixel     = {PIXEL_BITS{1'b0}};
        out_ready    = 1'b0;

        received_count = 0;
        cycle_count    = 0;

        previous_stall  = 1'b0;
        previous_window = {(
            KERNEL_WIDTH * KERNEL_HEIGHT * PIXEL_BITS
        ){1'b0}};

        previous_x = {X_BITS{1'b0}};
        previous_y = {Y_BITS{1'b0}};

        done = 1'b0;


        // -----------------------------------------------
        // Parameter validation
        // -----------------------------------------------

        if (STRIDE <= 0) begin
            $display("TC%02d FAIL: STRIDE must be positive", TEST_ID);
            $fatal(1);
        end

        if (
            (KERNEL_WIDTH <= 0) ||
            (KERNEL_HEIGHT <= 0)
        ) begin
            $display("TC%02d FAIL: invalid kernel dimensions", TEST_ID);
            $fatal(1);
        end

        if (
            (KERNEL_WIDTH > IMG_WIDTH) ||
            (KERNEL_HEIGHT > IMG_HEIGHT)
        ) begin
            $display("TC%02d FAIL: kernel exceeds image dimensions", TEST_ID);
            $fatal(1);
        end

        if (
            (IMG_WIDTH <= 0) ||
            (IMG_HEIGHT <= 0) ||
            (PIXEL_BITS <= 0) ||
            (PIXEL_BITS > 32) ||
            (NUM_FRAMES <= 0)
        ) begin
            $display("TC%02d FAIL: invalid test parameters", TEST_ID);
            $fatal(1);
        end


        $display("");
        $display("==============================================");
        $display("TC%02d START", TEST_ID);
        $display("Image       : %0d x %0d", IMG_WIDTH, IMG_HEIGHT);
        $display("Kernel      : %0d x %0d", KERNEL_WIDTH, KERNEL_HEIGHT);
        $display("Stride      : %0d", STRIDE);
        $display("Frames      : %0d", NUM_FRAMES);
        $display("Output size : %0d x %0d", OUTPUT_WIDTH, OUTPUT_HEIGHT);
        $display("Windows     : %0d", TOTAL_WINDOWS);
        $display("==============================================");


        // -----------------------------------------------
        // Apply reset
        // -----------------------------------------------

        repeat (3) @(posedge clk);

        @(negedge clk);
        rst = 1'b0;


        // -----------------------------------------------
        // Send all image frames
        //
        // Raster order:
        // Frame -> Row -> Column
        // -----------------------------------------------

        for (f = 0; f < NUM_FRAMES; f = f + 1) begin

            $display(
                "TC%02d: Sending frame %0d",
                TEST_ID,
                f
            );

            for (y = 0; y < IMG_HEIGHT; y = y + 1) begin

                for (x = 0; x < IMG_WIDTH; x = x + 1) begin

                    send_pixel(f, x, y);

                end
            end
        end


        // -----------------------------------------------
        // Wait for all expected output windows
        // -----------------------------------------------

        wait (received_count == TOTAL_WINDOWS);


        // Allow additional cycles to detect extra outputs.
        repeat (5) @(posedge clk);

        #1;


        // -----------------------------------------------
        // Final count verification
        // -----------------------------------------------

        if (received_count != TOTAL_WINDOWS) begin
            $display(
                "TC%02d FAIL: output count mismatch",
                TEST_ID
            );
            $display(
                "Expected=%0d Actual=%0d",
                TOTAL_WINDOWS,
                received_count
            );
            $fatal(1);
        end


        $display("");
        $display("==============================================");
        $display("TC%02d PASS", TEST_ID);
        $display("Received windows: %0d", received_count);
        $display("==============================================");


        done = 1'b1;

    end

endmodule



// ============================================================
// Top-level testbench
// ============================================================

module tb_conv_line_buffer;

    wire done_tc01;
    wire done_tc02;
    wire done_tc03;
    wire done_tc04;
    wire done_tc05;


    // --------------------------------------------------------
    // TC01: Standard 3x2 kernel, stride 1
    // --------------------------------------------------------

    tb_conv_line_buffer_case #(
        .IMG_WIDTH     (5),
        .IMG_HEIGHT    (4),
        .PIXEL_BITS    (8),
        .KERNEL_WIDTH  (3),
        .KERNEL_HEIGHT (2),
        .STRIDE        (1),
        .NUM_FRAMES    (2),
        .TEST_ID       (1)
    ) tc01 (
        .done(done_tc01)
    );


    // --------------------------------------------------------
    // TC02: Rectangular 2x3 kernel, stride 2
    // --------------------------------------------------------

    tb_conv_line_buffer_case #(
        .IMG_WIDTH     (6),
        .IMG_HEIGHT    (5),
        .PIXEL_BITS    (8),
        .KERNEL_WIDTH  (2),
        .KERNEL_HEIGHT (3),
        .STRIDE        (2),
        .NUM_FRAMES    (2),
        .TEST_ID       (2)
    ) tc02 (
        .done(done_tc02)
    );


    // --------------------------------------------------------
    // TC03: 1x1 kernel
    // --------------------------------------------------------

    tb_conv_line_buffer_case #(
        .IMG_WIDTH     (4),
        .IMG_HEIGHT    (3),
        .PIXEL_BITS    (8),
        .KERNEL_WIDTH  (1),
        .KERNEL_HEIGHT (1),
        .STRIDE        (1),
        .NUM_FRAMES    (2),
        .TEST_ID       (3)
    ) tc03 (
        .done(done_tc03)
    );


    // --------------------------------------------------------
    // TC04: Horizontal 3x1 kernel
    // --------------------------------------------------------

    tb_conv_line_buffer_case #(
        .IMG_WIDTH     (5),
        .IMG_HEIGHT    (3),
        .PIXEL_BITS    (8),
        .KERNEL_WIDTH  (3),
        .KERNEL_HEIGHT (1),
        .STRIDE        (1),
        .NUM_FRAMES    (2),
        .TEST_ID       (4)
    ) tc04 (
        .done(done_tc04)
    );


    // --------------------------------------------------------
    // TC05: Vertical 1x2 kernel, stride 2
    // --------------------------------------------------------

    tb_conv_line_buffer_case #(
        .IMG_WIDTH     (5),
        .IMG_HEIGHT    (4),
        .PIXEL_BITS    (8),
        .KERNEL_WIDTH  (1),
        .KERNEL_HEIGHT (2),
        .STRIDE        (2),
        .NUM_FRAMES    (2),
        .TEST_ID       (5)
    ) tc05 (
        .done(done_tc05)
    );


    // --------------------------------------------------------
    // Global timeout
    // --------------------------------------------------------

    initial begin

        #1000000;

        $display("");
        $display("GLOBAL FAIL: simulation timeout");

        $fatal(1);

    end


    // --------------------------------------------------------
    // Wait for all test cases
    // --------------------------------------------------------

    localparam integer EXPECTED_TOTAL_WINDOWS =
        (3 * 3 * 2) +   // TC01: (5-3+1)*(4-2+1)*2 = 3*3*2 = 18
        (3 * 2 * 2) +   // TC02: ((6-2)/2+1)*((5-3)/2+1)*2 = 3*2*2 = 12
        (4 * 3 * 2) +   // TC03: 4*3*2 = 24
        (3 * 3 * 2) +   // TC04: 3*3*2 = 18
        (5 * 2 * 2);    // TC05: 5*((4-2)/2+1)*2 = 5*2*2 = 20  -> total = 92

    initial begin

        wait (
            done_tc01 &&
            done_tc02 &&
            done_tc03 &&
            done_tc04 &&
            done_tc05
        );

        $display("");
        $display("==============================================");
        $display("ALL CONV LINE BUFFER TESTS PASSED");
        $display("Total test cases : 5");
        $display("Total windows    : %0d", EXPECTED_TOTAL_WINDOWS);
        $display("==============================================");

        $finish;

    end

endmodule
