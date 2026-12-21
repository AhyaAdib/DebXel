module uart_echo_fifo_top #(
    parameter integer CLKS_PER_BIT = 104,
    parameter integer FIFO_DEPTH   = 16
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       uart_rx,
    output wire       uart_tx,
    output wire [1:0] led
);

    wire [7:0] rx_data;
    wire       rx_valid;

    wire [7:0] fifo_dout;
    wire       fifo_full;
    wire       fifo_empty;

    wire       tx_busy;
    reg        fifo_rd_en;
    reg        tx_start;
    reg  [7:0] tx_data_reg;

    uart_rx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) u_rx (
        .clk       (clk),
        .rx_serial (uart_rx),
        .rx_data   (rx_data),
        .rx_valid  (rx_valid)
    );

    sync_fifo #(
        .DATA_WIDTH(8),
        .DEPTH     (FIFO_DEPTH)
    ) u_tx_fifo (
        .clk   (clk),
        .rst   (rst),
        .wr_en (rx_valid && !fifo_full),
        .din   (rx_data),
        .rd_en (fifo_rd_en),
        .dout  (fifo_dout),
        .full  (fifo_full),
        .empty (fifo_empty)
    );

    uart_tx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) u_tx (
        .clk       (clk),
        .tx_start  (tx_start),
        .tx_data   (tx_data_reg),
        .tx_serial (uart_tx),
        .tx_busy   (tx_busy)
    );

    localparam [2:0] CTRL_IDLE           = 3'd0;
    localparam [2:0] CTRL_FIFO_WAIT      = 3'd1;
    localparam [2:0] CTRL_FIFO_LOAD      = 3'd2;
    localparam [2:0] CTRL_TX_START       = 3'd3;
    localparam [2:0] CTRL_WAIT_BUSY_HIGH = 3'd4;
    localparam [2:0] CTRL_WAIT_BUSY_LOW  = 3'd5;

    reg [2:0] ctrl_state;

    always @(posedge clk) begin
        if (rst) begin
            fifo_rd_en  <= 1'b0;
            tx_start    <= 1'b0;
            tx_data_reg <= 8'h00;
            ctrl_state  <= CTRL_IDLE;
        end else begin
            fifo_rd_en <= 1'b0;
            tx_start   <= 1'b0;

            case (ctrl_state)
                CTRL_IDLE: begin
                    if (!fifo_empty && !tx_busy) begin
                        fifo_rd_en <= 1'b1;
                        ctrl_state <= CTRL_FIFO_WAIT;
                    end
                end

                CTRL_FIFO_WAIT: begin
                    ctrl_state <= CTRL_FIFO_LOAD;
                end

                CTRL_FIFO_LOAD: begin
                    tx_data_reg <= fifo_dout;
                    ctrl_state  <= CTRL_TX_START;
                end

                CTRL_TX_START: begin
                    tx_start   <= 1'b1;
                    ctrl_state <= CTRL_WAIT_BUSY_HIGH;
                end

                CTRL_WAIT_BUSY_HIGH: begin
                    if (tx_busy)
                        ctrl_state <= CTRL_WAIT_BUSY_LOW;
                end

                CTRL_WAIT_BUSY_LOW: begin
                    if (!tx_busy)
                        ctrl_state <= CTRL_IDLE;
                end

                default: begin
                    ctrl_state <= CTRL_IDLE;
                end
            endcase
        end
    end

    // --- LED Pulse-Stretchers (40 ms @ 12 MHz) ---
    localparam integer CLKS_FREQ_HZ = 12_000_000;
    localparam integer BLINK_MS     = 40;
    localparam integer BLINK_TICKS  = (CLKS_FREQ_HZ / 1000) * BLINK_MS;
    localparam integer CNT_W        = $clog2(BLINK_TICKS);
    localparam [CNT_W-1:0] MAX_CNT  = BLINK_TICKS - 1;

    reg [CNT_W-1:0] rx_led_cnt;
    reg [CNT_W-1:0] tx_led_cnt;
    reg             rx_led_reg;
    reg             tx_led_reg;

    always @(posedge clk) begin
        if (rst) begin
            rx_led_cnt <= {CNT_W{1'b0}};
            rx_led_reg <= 1'b0;
        end else if (rx_valid) begin
            rx_led_cnt <= MAX_CNT;
            rx_led_reg <= 1'b1;
        end else if (rx_led_cnt > 0) begin
            rx_led_cnt <= rx_led_cnt - 1'b1;
            rx_led_reg <= 1'b1;
        end else begin
            rx_led_reg <= 1'b0;
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            tx_led_cnt <= {CNT_W{1'b0}};
            tx_led_reg <= 1'b0;
        end else if (tx_busy) begin
            tx_led_cnt <= MAX_CNT;
            tx_led_reg <= 1'b1;
        end else if (tx_led_cnt > 0) begin
            tx_led_cnt <= tx_led_cnt - 1'b1;
            tx_led_reg <= 1'b1;
        end else begin
            tx_led_reg <= 1'b0;
        end
    end

    assign led[0] = rx_led_reg;
    assign led[1] = tx_led_reg;

endmodule
