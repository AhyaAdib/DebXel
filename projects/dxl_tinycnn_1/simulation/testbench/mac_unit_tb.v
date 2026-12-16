
`timescale 1ns / 1ps

module mac_unit_tb;

    reg clk;
    reg rst;
    reg enable;

    reg [7:0] a;
    reg [7:0] b;

    wire [31:0] acc;

    // DUT
    mac_unit #(
        .w_a(8),
        .w_b(8)
    ) uut (
        .clk(clk),
        .rst(rst),
        .enable(enable),
        .a(a),
        .b(b),
        .acc(acc)
    );

    // Clock: 10 ns period
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // Stimulus
    initial begin

        rst = 1;
        enable = 0;
        a = 0;
        b = 0;

        #20;

        rst = 0;
        enable = 1;

        // 10 * 5 = 50
        a = 10;
        b = 5;
        #10;

        // 20 * 3 = 60
        a = 20;
        b = 3;
        #10;

        // 15 * 4 = 60
        a = 15;
        b = 4;
        #10;

        // Disable: accumulator should hold
        enable = 0;
        a = 100;
        b = 100;
        #20;

        // Re-enable
        enable = 1;
        a = 2;
        b = 5;
        #10;

        // Reset during operation
        rst = 1;
        #10;

        rst = 0;
        enable = 1;
        a = 3;
        b = 4;
        #10;

        $finish;
    end

endmodule
