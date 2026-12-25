`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_dxl_uart_cnn_top;

    // Configuration from the generated header.
    localparam integer IMG_WIDTH     = `IMG_WIDTH_INPUT;
    localparam integer IMG_HEIGHT    = `IMG_HEIGHT_INPUT;
    localparam integer PIXEL_BITS    = `IMG_PIXEL_BITS;
    localparam integer ACC_BITS      = `CONVOLUTION_ACCUMULATOR_BITS;
    localparam integer KERNEL_WIDTH  = `CONVOLUTION_KERNEL_WIDTH;
    localparam integer KERNEL_HEIGHT = `CONVOLUTION_KERNEL_HEIGHT;
    localparam integer STRIDE        = `CONVOLUTION_STRIDE;

    localparam integer INPUT_BYTES   = `IMG_BYTES_INPUT;
    localparam integer OUTPUT_WIDTH  = `IMG_WIDTH_OUTPUT;
    localparam integer OUTPUT_HEIGHT = `IMG_HEIGHT_OUTPUT;
    localparam integer OUTPUT_PIXELS = `IMG_PIXELS_OUTPUT;
    localparam integer OUTPUT_BYTES  = ACC_BITS / 8;

    // Accelerated UART timing for behavioral simulation.
    localparam integer CLKS_PER_BIT = 32;
    localparam integer CLK_PERIOD   = 10;
    localparam integer BIT_TIME     = CLKS_PER_BIT * CLK_PERIOD;

    // DUT ports.
    reg        clk;
    reg        rst;
    reg        uart_rx_pin;
    wire       uart_tx_pin;
    wire [1:0] led;

    // Stimulus and scoreboard storage.
    reg  [7:0]                   image    [0:INPUT_BYTES-1];
    reg  signed [ACC_BITS-1:0]   expected [0:OUTPUT_PIXELS-1];
    reg  [ACC_BITS-1:0]          received_word;
    reg  [7:0]                   received_byte;

    integer errors;
    integer observed_packet_count;
    integer window_done_count;
    integer frame_done_count;

    integer i;
    integer b;

    dxl_uart_cnn_top #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) dut (
        .clk     (clk),
        .rst     (rst),
        .uart_rx (uart_rx_pin),
        .uart_tx (uart_tx_pin),
        .led     (led)
    );

    always #(CLK_PERIOD / 2) clk = ~clk;

    // Deterministic grayscale test frame.
    function [7:0] make_pixel;
        input integer px;
        input integer py;
        integer value;
        begin
            value      = (px * 7 + py * 11 + (px * py) % 17) & 255;
            make_pixel = value[7:0];
        end
    endfunction

    // Kernel tap lookup matching the active macro configuration.
    function integer get_coefficient;
        input integer row;
        input integer col;
        begin
            case ((row * KERNEL_WIDTH) + col)
                0: get_coefficient = `CONVOLUTION_KERNEL_COEFF_0_0;
                1: get_coefficient = `CONVOLUTION_KERNEL_COEFF_0_1;
                2: get_coefficient = `CONVOLUTION_KERNEL_COEFF_0_2;
                3: get_coefficient = `CONVOLUTION_KERNEL_COEFF_1_0;
                4: get_coefficient = `CONVOLUTION_KERNEL_COEFF_1_1;
                5: get_coefficient = `CONVOLUTION_KERNEL_COEFF_1_2;
                6: get_coefficient = `CONVOLUTION_KERNEL_COEFF_2_0;
                7: get_coefficient = `CONVOLUTION_KERNEL_COEFF_2_1;
                8: get_coefficient = `CONVOLUTION_KERNEL_COEFF_2_2;
                default: get_coefficient = 0;
            endcase
        end
    endfunction

    // Independent valid-convolution golden model.
    task build_reference;
        integer ox, oy, kx, ky, rx, ry;
        integer total;
        integer output_index;
        begin
            output_index = 0;

            for (ry = 0; ry < IMG_HEIGHT; ry = ry + 1) begin
                for (rx = 0; rx < IMG_WIDTH; rx = rx + 1) begin
                    image[(ry * IMG_WIDTH) + rx] = make_pixel(rx, ry);
                end
            end

            for (oy = 0; oy < OUTPUT_HEIGHT; oy = oy + 1) begin
                for (ox = 0; ox < OUTPUT_WIDTH; ox = ox + 1) begin
                    total = 0;
                    for (ky = 0; ky < KERNEL_HEIGHT; ky = ky + 1) begin
                        for (kx = 0; kx < KERNEL_WIDTH; kx = kx + 1) begin
                            total = total +
                                image[((oy * STRIDE + ky) * IMG_WIDTH) + (ox * STRIDE + kx)] *
                                get_coefficient(ky, kx);
                        end
                    end
                    expected[output_index] = total;
                    output_index = output_index + 1;
                end
            end

            $display("[INFO] Reference model generated");
            $display("[INFO] Input pixels  : %0d", INPUT_BYTES);
            $display("[INFO] Output pixels : %0d", OUTPUT_PIXELS);
        end
    endtask

    // 8N1 UART TX BFM driving DUT uart_rx.
    task uart_send_byte;
        input [7:0] data;
        integer bit_number;
        begin
            uart_rx_pin = 1'b0;
            #(BIT_TIME);

            for (bit_number = 0; bit_number < 8; bit_number = bit_number + 1) begin
                uart_rx_pin = data[bit_number];
                #(BIT_TIME);
            end

            uart_rx_pin = 1'b1;
            #(BIT_TIME);
        end
    endtask

    // 8N1 UART RX BFM sampling DUT uart_tx.
    task uart_receive_byte;
        output [7:0] data;
        integer bit_number;
        begin
            wait (uart_tx_pin === 1'b1);
            @(negedge uart_tx_pin);

            #(BIT_TIME / 2);
            if (uart_tx_pin !== 1'b0) begin
                $display("[FAIL] Invalid UART start bit");
                errors = errors + 1;
            end

            for (bit_number = 0; bit_number < 8; bit_number = bit_number + 1) begin
                #(BIT_TIME);
                data[bit_number] = uart_tx_pin;
            end

            #(BIT_TIME);
            if (uart_tx_pin !== 1'b1) begin
                $display("[FAIL] Invalid UART stop bit");
                errors = errors + 1;
            end
        end
    endtask

    // Monitor engine FIFO handshakes and completion pulses.
    always @(posedge clk) begin
        if (rst) begin
            observed_packet_count <= 0;
            window_done_count     <= 0;
            frame_done_count      <= 0;
        end else begin
            if (dut.engine_out_valid && dut.engine_out_ready) begin
                if (observed_packet_count < OUTPUT_PIXELS) begin
                    if (dut.engine_x !== (observed_packet_count % OUTPUT_WIDTH)) begin
                        $display("[FAIL] X coordinate packet %0d", observed_packet_count);
                        errors = errors + 1;
                    end

                    if (dut.engine_y !== (observed_packet_count / OUTPUT_WIDTH)) begin
                        $display("[FAIL] Y coordinate packet %0d", observed_packet_count);
                        errors = errors + 1;
                    end

                    if (dut.engine_result !== expected[observed_packet_count]) begin
                        $display("[FAIL] Engine result packet %0d (Expected: %0d Actual: %0d)",
                                 observed_packet_count, expected[observed_packet_count],
                                 dut.engine_result);
                        errors = errors + 1;
                    end

                    if (dut.engine_overflow !== 1'b0) begin
                        $display("[FAIL] Unexpected overflow packet %0d", observed_packet_count);
                        errors = errors + 1;
                    end
                end
                observed_packet_count <= observed_packet_count + 1;
            end

            if (dut.window_done)
                window_done_count <= window_done_count + 1;

            if (dut.engine_frame_done) begin
                frame_done_count <= frame_done_count + 1;
                if (!dut.window_done) begin
                    $display("[FAIL] frame_done without window_done");
                    errors = errors + 1;
                end
            end
        end
    end

    initial begin
        $display("");
        $display("========================================");
        $display("     DXL TINYCNN TOP TESTBENCH");
        $display("========================================");

        clk           = 1'b0;
        rst           = 1'b1;
        uart_rx_pin   = 1'b1;
        errors        = 0;
        received_word = {ACC_BITS{1'b0}};
        received_byte = 8'h00;

        build_reference();

        repeat (20) @(posedge clk);
        rst = 1'b0;
        repeat (10) @(posedge clk);

        // TC01: Stream 1024 input bytes over UART.
        $display("\n[TC01] Full frame UART reception");
        for (i = 0; i < INPUT_BYTES; i = i + 1) begin
            uart_send_byte(image[i]);
        end
        $display("[PASS] All input bytes transmitted");

        // TC02: Receive and verify 3600 little-endian result bytes.
        $display("\n[TC02] Full convolution output");
        for (i = 0; i < OUTPUT_PIXELS; i = i + 1) begin
            received_word = {ACC_BITS{1'b0}};
            for (b = 0; b < OUTPUT_BYTES; b = b + 1) begin
                uart_receive_byte(received_byte);
                received_word[(b * 8) +: 8] = received_byte;
            end

            if ($signed(received_word) !== expected[i]) begin
                $display("[FAIL] UART result %0d (Expected: %0d Actual: %0d)",
                         i, expected[i], $signed(received_word));
                errors = errors + 1;
            end

            if ((i % 100) == 0) begin
                $display("[INFO] Received %0d / %0d results", i + 1, OUTPUT_PIXELS);
            end
        end
        $display("[PASS] All UART results verified");

        // TC03: Verify final packet, pulse counts, and return to idle.
        $display("\n[TC03] Completion verification");
        repeat (CLKS_PER_BIT * 4) @(posedge clk);

        if (observed_packet_count != OUTPUT_PIXELS) begin
            $display("[FAIL] Engine packets: %0d", observed_packet_count);
            errors = errors + 1;
        end

        if (window_done_count != OUTPUT_PIXELS) begin
            $display("[FAIL] Window completions: %0d", window_done_count);
            errors = errors + 1;
        end

        if (frame_done_count != 1) begin
            $display("[FAIL] Frame completion pulses: %0d", frame_done_count);
            errors = errors + 1;
        end

        wait (dut.frame_state == 2'd0 && dut.tx_state == 3'd0);
        if (led !== 2'b00) begin
            $display("[FAIL] Top did not return to idle");
            errors = errors + 1;
        end

        $display("");
        $display("========================================");
        $display("           TEST SUMMARY");
        $display("========================================");
        $display("Input pixels       : %0d", INPUT_BYTES);
        $display("Expected outputs   : %0d", OUTPUT_PIXELS);
        $display("Engine packets     : %0d", observed_packet_count);
        $display("Window completions : %0d", window_done_count);
        $display("Frame completions  : %0d", frame_done_count);
        $display("Errors             : %0d", errors);
        if (errors == 0)
            $display("\nALL INTEGRATED TESTS PASSED");
        else
            $display("\nINTEGRATED TEST FAILED");
        $display("========================================");

        $finish;
    end

    initial begin
        #60000000;
        $display("[FATAL] Simulation timeout");
        $finish;
    end

endmodule
