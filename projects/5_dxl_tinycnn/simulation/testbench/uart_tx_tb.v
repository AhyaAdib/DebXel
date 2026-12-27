`timescale 1ns / 1ps

module uart_tx_tb;

    parameter CLKS_PER_BIT = 16;

    reg clk;
    reg tx_start;
    reg [7:0] tx_data;

    wire tx_serial;
    wire tx_busy;

    integer errors;

    uart_tx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) dut (
        .clk(clk),
        .tx_start(tx_start),
        .tx_data(tx_data),
        .tx_serial(tx_serial),
        .tx_busy(tx_busy)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    task transmit_and_check;
        input [7:0] expected;
        integer i;
        reg sampled_bit;
        begin
            // Apply request away from the active clock edge.
            @(negedge clk);
            tx_data  = expected;
            tx_start = 1'b1;

            @(negedge clk);
            tx_start = 1'b0;

            // Wait until transmitter accepts the request.
            wait (tx_busy === 1'b1);

            // Wait for the start bit to appear.
            wait (tx_serial === 1'b0);

            // Sample at the center of the start bit.
            repeat (CLKS_PER_BIT / 2) @(posedge clk);

            if (tx_serial !== 1'b0) begin
                $display("ERROR: start bit was not low");
                errors = errors + 1;
            end

            // Sample the eight data bits, LSB first.
            for (i = 0; i < 8; i = i + 1) begin
                repeat (CLKS_PER_BIT) @(posedge clk);
                sampled_bit = tx_serial;

                if (sampled_bit !== expected[i]) begin
                    $display(
                        "ERROR: byte %02h bit %0d expected %b got %b",
                        expected, i, expected[i], sampled_bit
                    );
                    errors = errors + 1;
                end
            end

            // Sample the stop bit.
            repeat (CLKS_PER_BIT) @(posedge clk);

            if (tx_serial !== 1'b1) begin
                $display("ERROR: stop bit was not high");
                errors = errors + 1;
            end

            wait (tx_busy === 1'b0);
            repeat (2) @(negedge clk);

            $display("Checked TX byte: %02h", expected);
        end
    endtask

    initial begin
        tx_start = 1'b0;
        tx_data = 8'h00;
        errors = 0;

        $display("\n===== UART TX TEST =====");

        repeat (5) @(negedge clk);

        if (tx_serial !== 1'b1) begin
            $display("ERROR: TX should idle high");
            errors = errors + 1;
        end else begin
            $display("PASS: TX idle high");
        end

        transmit_and_check(8'hA5);
        transmit_and_check(8'h00);
        transmit_and_check(8'hFF);
        transmit_and_check(8'h3C);

        if (errors == 0)
            $display("\n===== UART TX TEST PASSED =====");
        else
            $display("\n===== UART TX TEST FAILED: %0d errors =====", errors);

        $finish;
    end

endmodule
