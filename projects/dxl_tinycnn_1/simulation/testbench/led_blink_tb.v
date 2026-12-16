`timescale 1ns / 1ps

module led_blink_tb;

    reg clk = 1'b0;
    wire led;

    integer toggle_count = 0;

    // 100 MHz clock: 10 ns period
    always #5 clk = ~clk;

    // Small COUNT_MAX for fast simulation
    led_blink #(
        .COUNT_MAX(3)
    ) dut (
        .clk(clk),
        .led(led)
    );

    always @(posedge clk) begin
        #1;
        if (led)
            toggle_count = toggle_count + 1;
    end

    initial begin
        $display("Starting LED blink test");

        // COUNT_MAX=3: toggle occurs on the 4th rising edge
        repeat (3) @(posedge clk);
        #2;

        if (led !== 1'b0)
            $fatal(1, "FAIL: LED toggled too early");

        @(posedge clk);
        #2;

        if (led !== 1'b1)
            $fatal(1, "FAIL: LED did not toggle HIGH");

        // Wait for the next toggle
        repeat (4) @(posedge clk);
        #2;

        if (led !== 1'b0)
            $fatal(1, "FAIL: LED did not toggle LOW");

        $display("PASS: LED toggled HIGH and LOW correctly");
        $finish;
    end

endmodule
