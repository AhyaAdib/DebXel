
module mac_unit #(
    parameter w_a = 8,
    parameter w_b = 8
)(
    input wire clk,
    input wire rst,
    input wire enable,

    input wire [w_a-1:0] a,
    input wire [w_b-1:0] b,

    output reg [(w_a+w_b)*2-1:0] acc
);

    
    reg [w_a+w_b-1:0] prod;

    always @(posedge clk) begin

        if (rst) begin
            acc  <= 0;
            prod <= 0;
        end

        else if (enable) begin
            prod <= a * b;
            acc  <= acc + (a * b);
        end

    end

endmodule
