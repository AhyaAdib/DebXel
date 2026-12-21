module uart_echo_top #(
    parameter integer CLKS_PER_BIT = 104
)(
    input  wire clk,
    input  wire uart_rx,
    output wire uart_tx
);

    wire [7:0] received_data;
    wire       receive_valid;
    wire       transmitter_busy;

    uart_rx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) uart_receiver (
        .clk       (clk),
        .rx_serial (uart_rx),
        .rx_data   (received_data),
        .rx_valid  (receive_valid)
    );

    uart_tx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) uart_transmitter (
        .clk       (clk),
        .tx_start  (receive_valid),
        .tx_data   (received_data),
        .tx_serial (uart_tx),
        .tx_busy   (transmitter_busy)
    );

endmodule
