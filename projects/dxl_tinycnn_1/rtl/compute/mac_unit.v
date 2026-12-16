
(* use_dsp = "yes" *)
module mac_unit #(
    parameter w_a = 8,
    parameter w_b = 8
)(
    input wire clk,
    input wire rst,
    input wire enable,

    input wire [w_a-1:0] a,
    input wire [w_b-1:0] b,

    output reg [2*(w_a+w_b)-1:0] acc
);

    localparam W_PROD = w_a + w_b;

    wire [W_PROD-1:0] prod;

    assign prod = a * b;

    always @(posedge clk) begin
        if (rst) begin
            acc <= 0;
        end
        else if (enable) begin
            acc <= acc + prod;
        end
    end

endmodule
