`timescale 1ns / 1ps

module uart_echo_fifo_tb;

    parameter CLKS_PER_BIT = 16;
    parameter FIFO_DEPTH   = 4;

    reg        clk;
    reg        rst;
    reg        uart_rx;

    wire       uart_tx;
    wire [1:0] led;

    integer errors;

    // FIXED: Port names updated to match uart_echo_fifo_top (uart_rx, uart_tx, led)
    uart_echo_fifo_top #(
        .CLKS_PER_BIT(CLKS_PER_BIT),
        .FIFO_DEPTH  (FIFO_DEPTH)
    ) dut (
        .clk     (clk),
        .rst     (rst),
        .uart_rx (uart_rx),
        .uart_tx (uart_tx),
        .led     (led)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    // Send one 8N1 UART frame to the FPGA.
    task send_uart_byte;
        input [7:0] data;
        integer i;
        begin
            uart_rx = 1'b0;
            repeat (CLKS_PER_BIT) @(posedge clk);

            for (i = 0; i < 8; i = i + 1) begin
                uart_rx = data[i];
                repeat (CLKS_PER_BIT) @(posedge clk);
            end

            uart_rx = 1'b1;
            repeat (CLKS_PER_BIT) @(posedge clk);
        end
    endtask

    // Receive one UART frame from the FPGA.
    task receive_uart_byte;
        output [7:0] data;
        integer i;
        begin
            // Wait for start bit.
            wait (uart_tx === 1'b0);

            // ADDED: Verify TX LED (led[1]) turns ON during transmission
            @(posedge clk);
            if (led[1] !== 1'b1) begin
                $display("ERROR: TX LED (led[1]) did not turn ON during TX");
                errors = errors + 1;
            end

            // Move to the center of the start bit.
            repeat ((CLKS_PER_BIT / 2) - 1) @(posedge clk);

            if (uart_tx !== 1'b0) begin
                $display("ERROR: invalid TX start bit");
                errors = errors + 1;
            end

            // Sample eight data bits, LSB first.
            for (i = 0; i < 8; i = i + 1) begin
                repeat (CLKS_PER_BIT) @(posedge clk);
                data[i] = uart_tx;
            end

            // Sample stop bit.
            repeat (CLKS_PER_BIT) @(posedge clk);

            if (uart_tx !== 1'b1) begin
                $display("ERROR: invalid TX stop bit");
                errors = errors + 1;
            end
        end
    endtask

    task send_and_check;
        input [7:0] expected;
        reg [7:0] received;
        begin
            send_uart_byte(expected);

            // ADDED: Verify RX LED (led[0]) turns ON once byte is received
            repeat (3) @(posedge clk);
            if (led[0] !== 1'b1) begin
                $display("ERROR: RX LED (led[0]) did not turn ON after RX");
                errors = errors + 1;
            end

            receive_uart_byte(received);

            if (received !== expected) begin
                $display(
                    "ERROR: sent %02h, received %02h",
                    expected, received
                );
                errors = errors + 1;
            end else begin
                $display("PASS: echo %02h (RX LED=%b, TX LED=%b)", received, led[0], led[1]);
            end
        end
    endtask

    initial begin
        rst     = 1'b1;
        uart_rx = 1'b1;
        errors  = 0;

        $display("\n===== UART FIFO ECHO TEST =====");

        repeat (5) @(negedge clk);
        rst = 1'b0;

        repeat (5) @(negedge clk);

        if (led !== 2'b00) begin
            $display("ERROR: LEDs should be OFF after reset, got %b", led);
            errors = errors + 1;
        end

        send_and_check(8'hA5);
        send_and_check(8'h00);
        send_and_check(8'hFF);
        send_and_check(8'h3C);
        send_and_check(8'h81);
        send_and_check(8'h7E);

        // ADDED: Wait for the 480,000-cycle LED pulse stretcher to expire and verify LEDs turn OFF
        $display("Waiting for LED pulse-stretchers to expire...");
        repeat (480_010) @(posedge clk);

        if (led !== 2'b00) begin
            $display("ERROR: LEDs did not turn OFF after timeout, got %b", led);
            errors = errors + 1;
        end else begin
            $display("PASS: Both RX and TX LEDs turned OFF cleanly");
        end

        if (errors == 0)
            $display("\n===== UART FIFO ECHO TEST PASSED =====");
        else
            $display(
                "\n===== UART FIFO ECHO TEST FAILED: %0d errors =====",
                errors
            );

        $finish;
    end

endmodule
