module led_blink #(
  parameter integer COUNT_MAX = 49_999_999
)(
  input wire clk,
  output reg led = 1'b0
);

  reg [25:0] counter = 0;

  always @(posedge clk) begin
    if (counter == COUNT_MAX) begin
      counter <= 0;
      led <= ~led;
    end 
    else begin
      counter <= counter + 1'b1;
    end
  end 

endmodule


