`timescale 1ns / 1ps

module uart_rx_tb;

    parameter CLKS_PER_BIT = 16;

    reg clk;
    reg rx_serial;

    wire [7:0] rx_data;
    wire rx_valid;

    integer errors;
    integer valid_count;

    uart_rx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) dut (
        .clk(clk),
        .rx_serial(rx_serial),
        .rx_data(rx_data),
        .rx_valid(rx_valid)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    task uart_bit;
        input bit_value;
        begin
            rx_serial = bit_value;
            repeat (CLKS_PER_BIT) @(posedge clk);
        end
    endtask

    task send_uart_byte;
        input [7:0] data;
        integer i;
        begin
            // 8N1: start, 8 data bits LSB first, stop.
            uart_bit(1'b0);

            for (i = 0; i < 8; i = i + 1)
                uart_bit(data[i]);

            uart_bit(1'b1);
        end
    endtask

    task check_byte;
        input [7:0] expected;
        begin
            // Wait for a fresh rising edge of rx_valid
            @(posedge rx_valid);
            @(negedge clk); // Sample cleanly in the middle of the valid cycle

            if (rx_data !== expected) begin
                $display(
                    "ERROR: expected %02h, received %02h",
                    expected, rx_data
                );
                errors = errors + 1;
            end else begin
                $display("PASS: received %02h", rx_data);
            end

            valid_count = valid_count + 1;
        end
    endtask

    initial begin
        rx_serial = 1'b1;
        errors = 0;
        valid_count = 0;

        $display("\n===== UART RX TEST =====");

        // Allow synchronizer and receiver to settle.
        repeat (10) @(negedge clk);

        fork
            begin
                send_uart_byte(8'hA5);
                send_uart_byte(8'h00);
                send_uart_byte(8'hFF);
                send_uart_byte(8'h3C);
            end

            begin
                check_byte(8'hA5);
                check_byte(8'h00);
                check_byte(8'hFF);
                check_byte(8'h3C);
            end
        join

        // Invalid start bit: a short low pulse that returns high
        // before the receiver's start-bit midpoint check.
        @(negedge clk);
        rx_serial = 1'b0;
        repeat (2) @(negedge clk);
        rx_serial = 1'b1;

        repeat (CLKS_PER_BIT * 2) @(negedge clk);

        if (rx_valid) begin
            $display("ERROR: invalid start bit was accepted");
            errors = errors + 1;
        end else begin
            $display("PASS: invalid start bit rejected");
        end

        // Invalid stop bit: send a frame whose stop bit is low.
        @(negedge clk);
        rx_serial = 1'b0;
        repeat (CLKS_PER_BIT) @(posedge clk);

        repeat (8) begin
            rx_serial = 1'b0;
            repeat (CLKS_PER_BIT) @(posedge clk);
        end

        rx_serial = 1'b0;
        repeat (CLKS_PER_BIT) @(posedge clk);

        rx_serial = 1'b1;
        repeat (CLKS_PER_BIT * 2) @(posedge clk);

        if (rx_valid) begin
            $display("ERROR: invalid stop bit was accepted");
            errors = errors + 1;
        end else begin
            $display("PASS: invalid stop bit rejected");
        end

        if (valid_count != 4) begin
            $display("ERROR: expected 4 valid bytes, got %0d", valid_count);
            errors = errors + 1;
        end

        if (errors == 0)
            $display("\n===== UART RX TEST PASSED =====");
        else
            $display("\n===== UART RX TEST FAILED: %0d errors =====", errors);

        $finish;
    end

endmodule
