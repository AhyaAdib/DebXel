module tinycnn_top (
    input wire clk,
    input wire rst,
    
    input wire uart_rx,
    input wire uart_tx,
    
    output wire [15:0] led
);
    reg enable;
    reg [7:0] a;
    reg [7:0] b;

    wire [31:0] acc;

    mac_unit mac_inst (
        .clk(clk),
        .rst(rst),
        .enable(enable),
        .a(a),
        .b(b),
        .acc(acc)
    );

    assign led = acc[15:0];
    assign uart_tx = 1'b1;
    
endmodule
