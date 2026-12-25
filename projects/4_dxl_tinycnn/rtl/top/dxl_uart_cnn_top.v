`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module dxl_uart_cnn_top #(
    parameter integer CLKS_PER_BIT = `CLOCK_HZ / `UART_BAUD,
    parameter integer IMG_WIDTH    = `IMG_WIDTH_INPUT,
    parameter integer IMG_HEIGHT   = `IMG_HEIGHT_INPUT,
    parameter integer PIXEL_BITS   = `IMG_PIXEL_BITS,
    parameter integer COEFF_BITS   = `CONVOLUTION_COEFF_BITS,
    parameter integer ACC_BITS     = `CONVOLUTION_ACCUMULATOR_BITS,
    parameter integer KERNEL_WIDTH = `CONVOLUTION_KERNEL_WIDTH,
    parameter integer KERNEL_HEIGHT= `CONVOLUTION_KERNEL_HEIGHT,
    parameter integer STRIDE       = `CONVOLUTION_STRIDE,
    parameter integer INPUT_BYTES  = `IMG_BYTES_INPUT,
    parameter integer OUTPUT_PIXELS= `IMG_PIXELS_OUTPUT,
    parameter integer FIFO_DEPTH   = OUTPUT_PIXELS
)(
    input  wire       clk,
    input  wire       rst,

    input  wire       uart_rx,
    output wire       uart_tx,

    output wire [1:0] led
);

    // Derive bus widths and packet sizing from the active header.
    localparam integer TAP_COUNT = KERNEL_WIDTH * KERNEL_HEIGHT;
    localparam integer TAP_BITS  = (TAP_COUNT > 1) ? $clog2(TAP_COUNT) : 1;
    localparam integer X_BITS    = (IMG_WIDTH  > 1) ? $clog2(IMG_WIDTH)  : 1;
    localparam integer Y_BITS    = (IMG_HEIGHT > 1) ? $clog2(IMG_HEIGHT) : 1;

    localparam integer OUTPUT_BYTES_PER_RESULT = ACC_BITS / 8;
    localparam integer FRAME_ADDR_BITS = (INPUT_BYTES > 1) ? $clog2(INPUT_BYTES) : 1;
    localparam integer RX_COUNT_BITS   = (INPUT_BYTES > 1) ? $clog2(INPUT_BYTES) : 1;
    localparam integer BYTE_INDEX_BITS =
        (OUTPUT_BYTES_PER_RESULT > 1) ? $clog2(OUTPUT_BYTES_PER_RESULT) : 1;
    localparam integer RESULT_COUNT_BITS = $clog2(OUTPUT_PIXELS + 1);

    // UART RX byte stream.
    wire [7:0] rx_data;
    wire       rx_valid;

    uart_rx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) u_uart_rx (
        .clk       (clk),
        .rst       (rst),
        .rx_serial (uart_rx),
        .rx_data   (rx_data),
        .rx_valid  (rx_valid)
    );

    // Frame buffer and feeder FSM state.
    localparam [1:0] RX_COLLECT  = 2'd0;
    localparam [1:0] FEED_REQ    = 2'd1;
    localparam [1:0] FEED_SEND   = 2'd2;
    localparam [1:0] WAIT_OUTPUT = 2'd3;

    reg [PIXEL_BITS-1:0]      frame_mem [0:INPUT_BYTES-1];
    reg [RX_COUNT_BITS-1:0]   rx_count;
    reg [FRAME_ADDR_BITS-1:0] frame_rd_addr;
    reg [PIXEL_BITS-1:0]      frame_pixel;
    reg                       pixel_valid;
    wire                      pixel_ready;
    wire                      pixel_transfer;

    reg [1:0]                 frame_state;
    reg                       frame_done_seen;
    reg                       frame_start_pulse;
    reg                       frame_done_clear;

    // Serializer FSM state (single driver for tx_results_sent).
    localparam [2:0] TX_IDLE      = 3'd0;
    localparam [2:0] TX_START     = 3'd1;
    localparam [2:0] TX_WAIT_HIGH = 3'd2;
    localparam [2:0] TX_WAIT_LOW  = 3'd3;

    reg [2:0]                    tx_state;
    reg                          tx_start;
    reg [7:0]                    tx_data;
    wire                         tx_busy;
    reg signed [ACC_BITS-1:0]    result_reg;
    reg [BYTE_INDEX_BITS-1:0]    byte_index;
    reg [RESULT_COUNT_BITS-1:0]  tx_results_sent;

    // Engine signals.
    wire [TAP_BITS-1:0]          coeff_addr;
    wire signed [COEFF_BITS-1:0] coeff_data;
    wire                         engine_out_valid;
    wire                         engine_out_ready;
    wire signed [ACC_BITS-1:0]   engine_result;
    wire                         engine_overflow;
    wire [X_BITS-1:0]            engine_x;
    wire [Y_BITS-1:0]            engine_y;
    wire                         window_done;
    wire                         engine_frame_done;
    wire                         fifo_full;
    wire                         fifo_empty;

    assign pixel_transfer = pixel_valid && pixel_ready;

    conv_weight_rom #(
        .KERNEL_WIDTH  (KERNEL_WIDTH),
        .KERNEL_HEIGHT (KERNEL_HEIGHT),
        .COEFF_BITS    (COEFF_BITS),
        .TAP_COUNT     (TAP_COUNT),
        .TAP_BITS      (TAP_BITS)
    ) u_weight_rom (
        .clk        (clk),
        .rst        (rst),
        .coeff_addr (coeff_addr),
        .coeff_data (coeff_data)
    );

    conv_engine #(
        .IMG_WIDTH     (IMG_WIDTH),
        .IMG_HEIGHT    (IMG_HEIGHT),
        .PIXEL_BITS    (PIXEL_BITS),
        .COEFF_BITS    (COEFF_BITS),
        .ACC_BITS      (ACC_BITS),
        .KERNEL_WIDTH  (KERNEL_WIDTH),
        .KERNEL_HEIGHT (KERNEL_HEIGHT),
        .STRIDE        (STRIDE),
        .FIFO_DEPTH    (FIFO_DEPTH)
    ) u_conv_engine (
        .clk          (clk),
        .rst          (rst),
        .in_valid     (pixel_valid),
        .in_ready     (pixel_ready),
        .in_pixel     (frame_pixel),
        .coeff_addr   (coeff_addr),
        .coeff_data   (coeff_data),
        .out_valid    (engine_out_valid),
        .out_ready    (engine_out_ready),
        .out_result   (engine_result),
        .out_overflow (engine_overflow),
        .out_x        (engine_x),
        .out_y        (engine_y),
        .window_done  (window_done),
        .frame_done   (engine_frame_done),
        .fifo_full    (fifo_full),
        .fifo_empty   (fifo_empty)
    );

    // Frame input and replay control.
    always @(posedge clk) begin
        if (rst) begin
            frame_state       <= RX_COLLECT;
            rx_count          <= {RX_COUNT_BITS{1'b0}};
            frame_rd_addr     <= {FRAME_ADDR_BITS{1'b0}};
            frame_pixel       <= {PIXEL_BITS{1'b0}};
            pixel_valid       <= 1'b0;
            frame_done_seen   <= 1'b0;
            frame_start_pulse <= 1'b0;
        end else begin
            frame_start_pulse <= 1'b0;

            if (engine_frame_done)
                frame_done_seen <= 1'b1;
            else if (frame_done_clear)
                frame_done_seen <= 1'b0;

            case (frame_state)
                RX_COLLECT: begin
                    pixel_valid <= 1'b0;
                    if (rx_valid) begin
                        frame_mem[rx_count] <= rx_data;
                        if (rx_count == INPUT_BYTES - 1) begin
                            rx_count          <= {RX_COUNT_BITS{1'b0}};
                            frame_rd_addr     <= {FRAME_ADDR_BITS{1'b0}};
                            frame_done_seen   <= 1'b0;
                            frame_start_pulse <= 1'b1;
                            frame_state       <= FEED_REQ;
                        end else begin
                            rx_count <= rx_count + {{(RX_COUNT_BITS-1){1'b0}}, 1'b1};
                        end
                    end
                end

                FEED_REQ: begin
                    frame_pixel <= frame_mem[frame_rd_addr];
                    pixel_valid <= 1'b1;
                    frame_state <= FEED_SEND;
                end

                FEED_SEND: begin
                    if (pixel_transfer) begin
                        pixel_valid <= 1'b0;
                        if (frame_rd_addr == INPUT_BYTES - 1) begin
                            frame_state <= WAIT_OUTPUT;
                        end else begin
                            frame_rd_addr <= frame_rd_addr + {{(FRAME_ADDR_BITS-1){1'b0}}, 1'b1};
                            frame_state   <= FEED_REQ;
                        end
                    end
                end

                WAIT_OUTPUT: begin
                    if (frame_done_seen &&
                        (tx_results_sent == OUTPUT_PIXELS) &&
                        fifo_empty &&
                        (tx_state == TX_IDLE)) begin
                        frame_state <= RX_COLLECT;
                    end
                end

                default: begin
                    frame_state <= RX_COLLECT;
                    pixel_valid <= 1'b0;
                end
            endcase
        end
    end

    uart_tx #(
        .CLKS_PER_BIT(CLKS_PER_BIT)
    ) u_uart_tx (
        .clk       (clk),
        .rst       (rst),
        .tx_start  (tx_start),
        .tx_data   (tx_data),
        .tx_serial (uart_tx),
        .tx_busy   (tx_busy)
    );

    // Pop one FIFO packet only when the serializer is idle and ready to capture it.
    assign engine_out_ready = (tx_state == TX_IDLE) && engine_out_valid;

    always @(posedge clk) begin
        if (rst) begin
            tx_state         <= TX_IDLE;
            tx_start         <= 1'b0;
            tx_data          <= 8'h00;
            result_reg       <= {ACC_BITS{1'b0}};
            byte_index       <= {BYTE_INDEX_BITS{1'b0}};
            tx_results_sent  <= {RESULT_COUNT_BITS{1'b0}};
            frame_done_clear <= 1'b0;
        end else begin
            tx_start         <= 1'b0;
            frame_done_clear <= 1'b0;

            if (frame_start_pulse) begin
                tx_results_sent <= {RESULT_COUNT_BITS{1'b0}};
            end

            case (tx_state)
                TX_IDLE: begin
                    if (engine_out_valid) begin
                        result_reg <= engine_result;
                        byte_index <= {BYTE_INDEX_BITS{1'b0}};
                        tx_state   <= TX_START;
                    end
                end

                TX_START: begin
                    tx_data    <= result_reg[(byte_index * 8) +: 8];
                    tx_start   <= 1'b1;
                    tx_state   <= TX_WAIT_HIGH;
                end

                TX_WAIT_HIGH: begin
                    if (tx_busy)
                        tx_state <= TX_WAIT_LOW;
                end

                TX_WAIT_LOW: begin
                    if (!tx_busy) begin
                        if (byte_index == OUTPUT_BYTES_PER_RESULT - 1) begin
                            tx_results_sent <= tx_results_sent + {{(RESULT_COUNT_BITS-1){1'b0}}, 1'b1};
                            if (tx_results_sent + 1'b1 == OUTPUT_PIXELS)
                                frame_done_clear <= 1'b1;
                            tx_state <= TX_IDLE;
                        end else begin
                            byte_index <= byte_index + {{(BYTE_INDEX_BITS-1){1'b0}}, 1'b1};
                            tx_state   <= TX_START;
                        end
                    end
                end

                default: begin
                    tx_state <= TX_IDLE;
                    tx_start <= 1'b0;
                end
            endcase
        end
    end

    assign led[0] = (frame_state != RX_COLLECT);
    assign led[1] = (tx_state != TX_IDLE) || tx_busy;

endmodule
