`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module conv_controller #(
    parameter integer IMG_WIDTH     = `IMG_WIDTH_INPUT,
    parameter integer IMG_HEIGHT    = `IMG_HEIGHT_INPUT,
    parameter integer PIXEL_BITS    = `IMG_PIXEL_BITS,
    parameter integer COEFF_BITS    = `CONVOLUTION_COEFF_BITS,
    parameter integer ACC_BITS      = `CONVOLUTION_ACCUMULATOR_BITS,
    parameter integer KERNEL_WIDTH  = `CONVOLUTION_KERNEL_WIDTH,
    parameter integer KERNEL_HEIGHT = `CONVOLUTION_KERNEL_HEIGHT,
    parameter integer STRIDE        = `CONVOLUTION_STRIDE,

    parameter integer X_BITS =
        (IMG_WIDTH > 1) ? $clog2(IMG_WIDTH) : 1,

    parameter integer Y_BITS =
        (IMG_HEIGHT > 1) ? $clog2(IMG_HEIGHT) : 1,

    parameter integer TAP_COUNT =
        KERNEL_WIDTH * KERNEL_HEIGHT,

    parameter integer TAP_BITS =
        (TAP_COUNT > 1) ? $clog2(TAP_COUNT) : 1,

    parameter integer OUT_WIDTH =
        ((IMG_WIDTH - KERNEL_WIDTH) / STRIDE) + 1,

    parameter integer OUT_HEIGHT =
        ((IMG_HEIGHT - KERNEL_HEIGHT) / STRIDE) + 1
)(
    input  wire                         clk,
    input  wire                         rst,

    // Pixel input
    input  wire                         in_valid,
    output wire                         in_ready,
    input  wire [PIXEL_BITS-1:0]        in_pixel,

    // Coefficient ROM
    output wire [TAP_BITS-1:0]          coeff_addr,
    input  wire signed [COEFF_BITS-1:0] coeff_data,

    // Convolution result
    output wire                         out_valid,
    input  wire                         out_ready,
    output wire signed [ACC_BITS-1:0]   out_result,
    output wire                         out_overflow,

    // Result coordinates
    output reg  [X_BITS-1:0]            out_x,
    output reg  [Y_BITS-1:0]            out_y,

    // Completion pulses
    output reg                          window_done,
    output reg                          frame_done
);

    // FSM States
    localparam [2:0] IDLE     = 3'd0;
    localparam [2:0] MAC_ADDR = 3'd1;
    localparam [2:0] MAC_FEED = 3'd2;
    localparam [2:0] MAC_WAIT = 3'd3;

    localparam integer WINDOW_BITS =
        KERNEL_WIDTH * KERNEL_HEIGHT * PIXEL_BITS;

    reg [2:0] state;

    // Internal Signals
    //
    wire                   lb_input_ready;
    wire                   lb_valid;
    wire                   lb_ready;

    wire [X_BITS-1:0]      lb_x;
    wire [Y_BITS-1:0]      lb_y;
    wire [WINDOW_BITS-1:0] lb_window;

    reg  [WINDOW_BITS-1:0] window_reg;
    reg  [TAP_BITS-1:0]    tap_index;

    wire                   mac_valid;
    wire                   mac_ready;
    wire                   mac_first;
    wire                   mac_last;
    wire                   mac_transfer;

    wire [PIXEL_BITS-1:0]  mac_pixel;

    wire                   mac_out_valid;
    wire                   mac_out_ready;
    wire                   result_transfer;

    wire signed [ACC_BITS-1:0] mac_result;
    wire                       mac_overflow;

    wire window_transfer;
    wire last_window_in_frame;

    // Line Buffer Handshake
    assign lb_ready = (state == IDLE);
    assign window_transfer =
        lb_valid && lb_ready;
    assign in_ready = lb_input_ready;

    // MAC Control
    assign coeff_addr = tap_index;

    assign mac_pixel =
        window_reg[(tap_index * PIXEL_BITS) +: PIXEL_BITS];

    assign mac_valid =
        (state == MAC_FEED);

    assign mac_first =
        (tap_index == {TAP_BITS{1'b0}});

    assign mac_last =
        (tap_index == TAP_COUNT - 1);

    assign mac_transfer =
        mac_valid && mac_ready;

    // MAC Output Handskae
    assign mac_out_ready =
        (state == MAC_WAIT) && out_ready;

    assign result_transfer =
        mac_out_valid && mac_out_ready;

    assign out_valid =
        (state == MAC_WAIT) && mac_out_valid;

    assign out_result   = mac_result;
    assign out_overflow = mac_overflow;

    // Frame Completion
    // Still no padding.
    assign last_window_in_frame =
        (out_x == OUT_WIDTH - 1) &&
        (out_y == OUT_HEIGHT - 1);

    // Line Buffer Instance
    conv_line_buffer #(
        .IMG_WIDTH     (IMG_WIDTH),
        .IMG_HEIGHT    (IMG_HEIGHT),
        .PIXEL_BITS    (PIXEL_BITS),
        .KERNEL_WIDTH  (KERNEL_WIDTH),
        .KERNEL_HEIGHT (KERNEL_HEIGHT),
        .STRIDE        (STRIDE),
        .X_BITS        (X_BITS),
        .Y_BITS        (Y_BITS)
    ) u_line_buffer (
        .clk        (clk),
        .rst        (rst),

        .in_valid   (in_valid),
        .in_ready   (lb_input_ready),
        .in_pixel   (in_pixel),

        .out_valid  (lb_valid),
        .out_ready  (lb_ready),
        .out_window (lb_window),

        .out_x      (lb_x),
        .out_y      (lb_y)
    );

    // MAC Instance
    conv_mac #(
        .PIXEL_BITS (PIXEL_BITS),
        .COEFF_BITS (COEFF_BITS),
        .ACC_BITS   (ACC_BITS)
    ) u_conv_mac (
        .clk          (clk),
        .rst          (rst),

        .in_valid     (mac_valid),
        .in_ready     (mac_ready),

        .in_pixel     (mac_pixel),
        .in_coeff     (coeff_data),

        .in_first     (mac_first),
        .in_last      (mac_last),

        .out_valid    (mac_out_valid),
        .out_ready    (mac_out_ready),

        .out_result   (mac_result),
        .out_overflow (mac_overflow)
    );

    // MAIN Controller
    always @(posedge clk) begin
        if (rst) begin
            state       <= IDLE;
            tap_index   <= {TAP_BITS{1'b0}};
            window_reg  <= {WINDOW_BITS{1'b0}};

            out_x       <= {X_BITS{1'b0}};
            out_y       <= {Y_BITS{1'b0}};

            window_done <= 1'b0;
            frame_done  <= 1'b0;

        end else begin

            // Default pulse values
            window_done <= 1'b0;
            frame_done  <= 1'b0;

            case (state)

                // Wait for a complete convolution window
                IDLE: begin
                    tap_index <= {TAP_BITS{1'b0}};

                    if (window_transfer) begin
                        window_reg <= lb_window;

                        out_x <= lb_x;
                        out_y <= lb_y;

                        state <= MAC_ADDR;
                    end
                end

                // Allow coefficient ROM to read tap
                MAC_ADDR: begin
                    state <= MAC_FEED;
                end

                // Send one pixel-coefficient pair
                MAC_FEED: begin
                    if (mac_transfer) begin

                        if (mac_last) begin
                            state <= MAC_WAIT;

                        end else begin
                            tap_index <= tap_index + 1'b1;
                            state <= MAC_ADDR;
                        end

                    end
                end

                // Wait for result acceptance
                MAC_WAIT: begin
                    if (result_transfer) begin

                        window_done <= 1'b1;

                        if (last_window_in_frame) begin
                            frame_done <= 1'b1;
                        end

                        tap_index <= {TAP_BITS{1'b0}};
                        state <= IDLE;
                    end
                end

                // Default recovery
                default: begin
                    state       <= IDLE;
                    tap_index   <= {TAP_BITS{1'b0}};
                    window_reg  <= {WINDOW_BITS{1'b0}};
                end

            endcase
        end
    end
endmodule
