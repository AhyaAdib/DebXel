`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_conv_controller;

    // Parameters derived from the active config header.
    localparam integer IMG_WIDTH     = `IMG_WIDTH_INPUT;
    localparam integer IMG_HEIGHT    = `IMG_HEIGHT_INPUT;
    localparam integer PIXEL_BITS    = `IMG_PIXEL_BITS;
    localparam integer COEFF_BITS    = `CONVOLUTION_COEFF_BITS;
    localparam integer ACC_BITS      = `CONVOLUTION_ACCUMULATOR_BITS;
    localparam integer KERNEL_WIDTH  = `CONVOLUTION_KERNEL_WIDTH;
    localparam integer KERNEL_HEIGHT = `CONVOLUTION_KERNEL_HEIGHT;
    localparam integer STRIDE        = `CONVOLUTION_STRIDE;

    localparam integer TAP_COUNT = KERNEL_WIDTH * KERNEL_HEIGHT;
    localparam integer TAP_BITS  = (TAP_COUNT > 1) ? $clog2(TAP_COUNT) : 1;
    localparam integer X_BITS    = (IMG_WIDTH  > 1) ? $clog2(IMG_WIDTH)  : 1;
    localparam integer Y_BITS    = (IMG_HEIGHT > 1) ? $clog2(IMG_HEIGHT) : 1;

    localparam integer OUT_WIDTH        = ((IMG_WIDTH  - KERNEL_WIDTH) / STRIDE) + 1;
    localparam integer OUT_HEIGHT       = ((IMG_HEIGHT - KERNEL_HEIGHT) / STRIDE) + 1;
    localparam integer EXPECTED_WINDOWS = OUT_WIDTH * OUT_HEIGHT;

    localparam real CLK_HALF_PERIOD = (1.0e9 / (2.0 * `CLOCK_HZ));

    // DUT ports and local memories.
    reg clk;
    reg rst;

    reg                          in_valid;
    wire                         in_ready;
    reg  [PIXEL_BITS-1:0]        in_pixel;

    wire [TAP_BITS-1:0]          coeff_addr;
    reg  signed [COEFF_BITS-1:0] coeff_data;
    reg  signed [COEFF_BITS-1:0] coeff_rom [0:TAP_COUNT-1];

    wire                         out_valid;
    reg                          out_ready;
    wire signed [ACC_BITS-1:0]   out_result;
    wire                         out_overflow;
    wire [X_BITS-1:0]            out_x;
    wire [Y_BITS-1:0]            out_y;
    wire                         window_done;
    wire                         frame_done;

    reg  [PIXEL_BITS-1:0]        image_mem [0:(IMG_WIDTH * IMG_HEIGHT)-1];

    // Testbench stimulus and scoreboard state.
    reg                          synth_mode;
    reg                          bp_override;
    reg                          bp_value;
    reg                          scoreboard_enable;

    integer received_windows;
    integer errors;
    integer cycle_count;
    integer window_done_count;
    integer frame_done_count;

    integer addr_step;
    reg     addr_seq_ok;
    reg     addr_check_active;

    reg                          hold_check_active;
    reg  signed [ACC_BITS-1:0]   hold_result_snapshot;
    reg                          hold_overflow_snapshot;
    integer                      hold_err;

    reg                          expect_pulse_next;
    reg                          expect_frame_next;
    integer                      pulse_err;

    conv_controller #(
        .IMG_WIDTH     (IMG_WIDTH),
        .IMG_HEIGHT    (IMG_HEIGHT),
        .PIXEL_BITS    (PIXEL_BITS),
        .COEFF_BITS    (COEFF_BITS),
        .ACC_BITS      (ACC_BITS),
        .KERNEL_WIDTH  (KERNEL_WIDTH),
        .KERNEL_HEIGHT (KERNEL_HEIGHT),
        .STRIDE        (STRIDE)
    ) dut (
        .clk          (clk),
        .rst          (rst),

        .in_valid     (in_valid),
        .in_ready     (in_ready),
        .in_pixel     (in_pixel),

        .coeff_addr   (coeff_addr),
        .coeff_data   (coeff_data),

        .out_valid    (out_valid),
        .out_ready    (out_ready),
        .out_result   (out_result),
        .out_overflow (out_overflow),

        .out_x        (out_x),
        .out_y        (out_y),

        .window_done  (window_done),
        .frame_done   (frame_done)
    );

    initial clk = 1'b0;
    always #CLK_HALF_PERIOD clk = ~clk;

    // Combinational coefficient ROM driven from the active macro kernel.
    always @(*) begin
        coeff_data = coeff_rom[coeff_addr];
    end

    task load_coeffs_from_macros;
        begin
            coeff_rom[0] = `CONVOLUTION_KERNEL_COEFF_0_0;
            coeff_rom[1] = `CONVOLUTION_KERNEL_COEFF_0_1;
            coeff_rom[2] = `CONVOLUTION_KERNEL_COEFF_0_2;

            coeff_rom[3] = `CONVOLUTION_KERNEL_COEFF_1_0;
            coeff_rom[4] = `CONVOLUTION_KERNEL_COEFF_1_1;
            coeff_rom[5] = `CONVOLUTION_KERNEL_COEFF_1_2;

            coeff_rom[6] = `CONVOLUTION_KERNEL_COEFF_2_0;
            coeff_rom[7] = `CONVOLUTION_KERNEL_COEFF_2_1;
            coeff_rom[8] = `CONVOLUTION_KERNEL_COEFF_2_2;
        end
    endtask

    task load_macro_image;
        integer n;
        begin
            synth_mode = 1'b0;
            for (n = 0; n < IMG_WIDTH * IMG_HEIGHT; n = n + 1) begin
                image_mem[n] = (n + 1) & ((1 << PIXEL_BITS) - 1);
            end
        end
    endtask

    task load_synthetic_image;
        integer r, c, idx;
        begin
            synth_mode = 1'b1;
            for (r = 0; r < IMG_HEIGHT; r = r + 1) begin
                for (c = 0; c < IMG_WIDTH; c = c + 1) begin
                    idx = r * IMG_WIDTH + c;
                    if ((r >= (IMG_HEIGHT / 2) - 2) && (r <= (IMG_HEIGHT / 2) + 1) &&
                        (c >= (IMG_WIDTH  / 2) - 2) && (c <= (IMG_WIDTH  / 2) + 1))
                        image_mem[idx] = {PIXEL_BITS{1'b1}};
                    else
                        image_mem[idx] = ((r * 7 + c * 3) & ((1 << PIXEL_BITS) - 1));
                end
            end
        end
    endtask

    function integer reference_conv;
        input integer ox;
        input integer oy;
        integer r, c;
        integer pixel_value;
        integer coefficient;
        integer total;
        begin
            total = 0;
            for (r = 0; r < KERNEL_HEIGHT; r = r + 1) begin
                for (c = 0; c < KERNEL_WIDTH; c = c + 1) begin
                    pixel_value = image_mem[(oy * STRIDE + r) * IMG_WIDTH + (ox * STRIDE + c)];
                    coefficient = coeff_rom[r * KERNEL_WIDTH + c];
                    total       = total + (pixel_value * coefficient);
                end
            end
            reference_conv = total;
        end
    endfunction

    // Single driver for periodic output backpressure.
    always @(negedge clk) begin
        if (rst) begin
            cycle_count <= 0;
            out_ready   <= 1'b0;
        end else begin
            cycle_count <= cycle_count + 1;
            if (bp_override) begin
                out_ready <= bp_value;
            end else begin
                out_ready <= (((cycle_count % 7) != 0) && ((cycle_count % 7) != 1));
            end
        end
    end

    // Scoreboard for completion pulses, coefficient address order, hold stability, and results.
    always @(posedge clk) begin
        if (rst) begin
            addr_step         <= 0;
            addr_seq_ok       <= 1'b1;
            expect_pulse_next <= 1'b0;
            expect_frame_next <= 1'b0;
            pulse_err         <= 0;
            hold_err          <= 0;
        end else begin
            if (expect_pulse_next) begin
                if (window_done !== 1'b1) begin
                    $display("[FAIL] Missing window_done pulse at t=%0t", $time);
                    pulse_err = pulse_err + 1;
                    errors    = errors + 1;
                end else begin
                    window_done_count = window_done_count + 1;
                end

                if (expect_frame_next) begin
                    if (frame_done !== 1'b1) begin
                        $display("[FAIL] Missing frame_done pulse at t=%0t", $time);
                        pulse_err = pulse_err + 1;
                        errors    = errors + 1;
                    end else begin
                        frame_done_count = frame_done_count + 1;
                    end
                end else begin
                    if (frame_done !== 1'b0) begin
                        $display("[FAIL] Premature frame_done pulse at t=%0t", $time);
                        pulse_err = pulse_err + 1;
                        errors    = errors + 1;
                    end
                end

                expect_pulse_next <= 1'b0;
                expect_frame_next <= 1'b0;
            end

            if (addr_check_active && dut.mac_valid && dut.mac_ready) begin
                if (coeff_addr !== addr_step[TAP_BITS-1:0]) begin
                    $display("[FAIL] Coefficient address mismatch. Expected=%0d Actual=%0d",
                             addr_step, coeff_addr);
                    addr_seq_ok = 1'b0;
                    errors      = errors + 1;
                end

                if (addr_step == (TAP_COUNT - 1))
                    addr_step <= 0;
                else
                    addr_step <= addr_step + 1;
            end

            if (hold_check_active && out_valid && !out_ready) begin
                if ((out_result !== hold_result_snapshot) ||
                    (out_overflow !== hold_overflow_snapshot)) begin
                    $display("[FAIL] Output changed under backpressure at t=%0t", $time);
                    hold_err = hold_err + 1;
                    errors   = errors + 1;
                end
            end

            if (scoreboard_enable && out_valid && out_ready) begin
                received_windows = received_windows + 1;

                if (out_result !== reference_conv(out_x, out_y)) begin
                    $display("[FAIL] Result mismatch win=%0d (%0d,%0d) exp=%0d act=%0d",
                             received_windows, out_x, out_y,
                             reference_conv(out_x, out_y), out_result);
                    errors = errors + 1;
                end

                if (!synth_mode && (out_overflow !== 1'b0)) begin
                    $display("[FAIL] Unexpected overflow win=%0d", received_windows);
                    errors = errors + 1;
                end

                if (out_x !== ((received_windows - 1) % OUT_WIDTH)) begin
                    $display("[FAIL] X coordinate mismatch win=%0d exp=%0d act=%0d",
                             received_windows, (received_windows - 1) % OUT_WIDTH, out_x);
                    errors = errors + 1;
                end

                if (out_y !== ((received_windows - 1) / OUT_WIDTH)) begin
                    $display("[FAIL] Y coordinate mismatch win=%0d exp=%0d act=%0d",
                             received_windows, (received_windows - 1) / OUT_WIDTH, out_y);
                    errors = errors + 1;
                end

                expect_pulse_next <= 1'b1;
                expect_frame_next <= (received_windows == EXPECTED_WINDOWS);
            end
        end
    end

    task apply_reset;
        begin
            @(negedge clk);
            rst               = 1'b1;
            in_valid          = 1'b0;
            in_pixel          = {PIXEL_BITS{1'b0}};
            bp_override       = 1'b1;
            bp_value          = 1'b0;
            scoreboard_enable = 1'b0;

            repeat (4) @(posedge clk);

            @(negedge clk);
            rst         = 1'b0;
            bp_override = 1'b0;
        end
    endtask

    task send_pixel_streaming;
        input [PIXEL_BITS-1:0] pixel;
        reg accepted;
        begin
            @(negedge clk);
            in_valid = 1'b1;
            in_pixel = pixel;
            accepted = 1'b0;

            while (!accepted) begin
                @(posedge clk);
                if (in_ready === 1'b1)
                    accepted = 1'b1;
            end
        end
    endtask

    task run_full_frame_test;
        input [8*32-1:0] label;
        integer idx;
        integer guard;
        integer run_errors_before;
        begin
            run_errors_before = errors;
            received_windows  = 0;
            window_done_count = 0;
            frame_done_count  = 0;
            addr_step         = 0;
            addr_seq_ok       = 1'b1;
            addr_check_active = 1'b1;
            scoreboard_enable = 1'b1;

            $display("\n[RUN] %0s (%0dx%0d -> %0dx%0d, %0d windows)",
                     label, IMG_WIDTH, IMG_HEIGHT, OUT_WIDTH, OUT_HEIGHT, EXPECTED_WINDOWS);

            for (idx = 0; idx < IMG_WIDTH * IMG_HEIGHT; idx = idx + 1) begin
                send_pixel_streaming(image_mem[idx]);
            end

            @(negedge clk);
            in_valid = 1'b0;

            guard = 0;
            while ((received_windows < EXPECTED_WINDOWS) && (guard < 500000)) begin
                @(posedge clk);
                guard = guard + 1;
            end

            repeat (3) @(posedge clk);
            addr_check_active = 1'b0;
            scoreboard_enable = 1'b0;

            if (received_windows !== EXPECTED_WINDOWS) begin
                $display("[FAIL] Window count mismatch. Expected=%0d Actual=%0d",
                         EXPECTED_WINDOWS, received_windows);
                errors = errors + 1;
            end

            if (window_done_count !== EXPECTED_WINDOWS) begin
                $display("[FAIL] window_done count mismatch. Expected=%0d Actual=%0d",
                         EXPECTED_WINDOWS, window_done_count);
                errors = errors + 1;
            end

            if (frame_done_count !== 1) begin
                $display("[FAIL] frame_done count mismatch. Expected=1 Actual=%0d",
                         frame_done_count);
                errors = errors + 1;
            end

            if (addr_seq_ok && (errors == run_errors_before))
                $display("[PASS] %0s verified (address sequence, coordinates, results, pulses)", label);
        end
    endtask

    task run_sustained_backpressure_test;
        integer idx;
        integer wait_stall;
        integer stall_cycles;
        begin
            $display("\n[RUN] Sustained output backpressure hold (dedicated frame)");

            apply_reset();

            @(negedge clk);
            bp_override = 1'b1;
            bp_value    = 1'b0;

            // Stream enough pixels to produce the first convolution window.
            for (idx = 0; idx < (IMG_WIDTH * (KERNEL_HEIGHT - 1)) + KERNEL_WIDTH; idx = idx + 1) begin
                send_pixel_streaming(image_mem[idx]);
            end

            @(negedge clk);
            in_valid = 1'b0;

            wait_stall = 0;
            while (!out_valid && (wait_stall < 2000)) begin
                @(posedge clk);
                wait_stall = wait_stall + 1;
            end

            if (!out_valid) begin
                $display("[FAIL] Sustained backpressure test did not reach out_valid");
                errors = errors + 1;
            end else begin
                @(negedge clk);
                hold_result_snapshot   = out_result;
                hold_overflow_snapshot = out_overflow;
                hold_err               = 0;
                hold_check_active      = 1'b1;

                for (stall_cycles = 0; stall_cycles < 6; stall_cycles = stall_cycles + 1) begin
                    @(posedge clk);
                    if (out_valid !== 1'b1) begin
                        $display("[FAIL] out_valid dropped during sustained backpressure");
                        hold_err = hold_err + 1;
                        errors   = errors + 1;
                    end
                end

                hold_check_active = 1'b0;

                // Release backpressure and confirm the held result is consumed.
                @(negedge clk);
                bp_value = 1'b1;
                @(posedge clk);

                @(negedge clk);
                bp_override = 1'b0;

                if (hold_err == 0)
                    $display("[PASS] Output held stable across sustained backpressure");
            end
        end
    endtask

    integer idx_reset;

    initial begin
        errors            = 0;
        received_windows  = 0;
        cycle_count       = 0;
        window_done_count = 0;
        frame_done_count  = 0;
        bp_override       = 1'b1;
        bp_value          = 1'b0;
        scoreboard_enable = 1'b0;
        hold_check_active = 1'b0;
        addr_check_active = 1'b0;
        synth_mode        = 1'b0;
        in_valid          = 1'b0;
        in_pixel          = {PIXEL_BITS{1'b0}};
        out_ready         = 1'b0;

        load_coeffs_from_macros();
        load_macro_image();

        $display("========================================");
        $display("        CONV CONTROLLER TESTBENCH");
        $display("========================================");

        apply_reset();

        // Macro-configured frame verification.
        run_full_frame_test("Macro Phase Frame");

        // Consecutive frame without reset to verify per-frame completion pulses.
        run_full_frame_test("Consecutive Macro Frame");

        // Dedicated frame with sustained backpressure before consumption.
        run_sustained_backpressure_test();

        // Mid-frame reset and strict per-signal clearing check.
        $display("\n[RUN] Mid-frame reset behavior");
        apply_reset();
        for (idx_reset = 0; idx_reset < (IMG_WIDTH * 2); idx_reset = idx_reset + 1) begin
            send_pixel_streaming(image_mem[idx_reset]);
        end
        @(negedge clk);
        in_valid = 1'b0;
        repeat (4) @(posedge clk);

        apply_reset();
        if ((out_valid !== 1'b0) ||
            (window_done !== 1'b0) ||
            (frame_done !== 1'b0)) begin
            $display("[FAIL] Signals not cleared after reset");
            errors = errors + 1;
        end else begin
            $display("[PASS] Reset cleared active flags");
        end

        // Synthetic stress frame at the end of the session.
        load_synthetic_image();
        run_full_frame_test("Synthetic Stress Frame");

        $display("");
        $display("========================================");
        $display("             TEST SUMMARY");
        $display("========================================");
        $display("Errors : %0d", errors);
        if (errors == 0)
            $display("RESULT : ALL TESTS PASSED");
        else
            $display("RESULT : TESTS FAILED");
        $display("========================================");

        $finish;
    end

    initial begin
        #100000000;
        $display("[FAIL] Simulation timeout at t=%0t win=%0d/%0d out_v=%b out_r=%b",
                 $time, received_windows, EXPECTED_WINDOWS, out_valid, out_ready);
        $finish;
    end

endmodule
