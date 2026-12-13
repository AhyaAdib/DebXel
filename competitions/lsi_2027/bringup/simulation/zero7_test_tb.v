`timescale 1ns / 1ps

module zero7_test_tb;

    // 1. Testbench clock signal
    reg clk;

    // 2. Output from the DUT
    wire led;

    // 3. Instantiate the design under test
    zero7_test dut (
        .clk(clk),
        .led(led)
    );

    // 4. Generate a 20 MHz clock
    initial begin
        clk = 1'b0;
        forever #25 clk = ~clk;
    end

    // 5. Run the simulation
    initial begin

        $display("Starting ZERO7 counter test...");

        // Wait for initial conditions
        #1;

        // Check initial state
        if (dut.counter !== 24'd0)
            $display("ERROR: Initial counter is not zero.");
        else
            $display("PASS: Initial counter is zero.");

        // Observe the first 20 clock cycles
        repeat (20) begin
            @(posedge clk);
            #1;

            $display(
                "Time=%0t ns | Counter=%0d | LED=%b",
                $time, dut.counter, led
            );
        end

        $display("Simulation completed.");

        $finish;
    end

endmodule
