`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module conv_engine #(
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
        ((IMG_HEIGHT - KERNEL_HEIGHT) / STRIDE) + 1,

    parameter integer FIFO_DEPTH =
        OUT_WIDTH * OUT_HEIGHT
)(
    input  wire                        clk,
    input  wire                        rst,

    // Pixel input stream.
    input  wire                        in_valid,
    output wire                        in_ready,
    input  wire [PIXEL_BITS-1:0]       in_pixel,

    // External synchronous coefficient ROM interface.
    output wire [TAP_BITS-1:0]         coeff_addr,
    input  wire signed [COEFF_BITS-1:0] coeff_data,

    // Buffered convolution output stream.
    output wire                        out_valid,
    input  wire                        out_ready,

    output wire signed [ACC_BITS-1:0]  out_result,
    output wire                        out_overflow,

    output wire [X_BITS-1:0]           out_x,
    output wire [Y_BITS-1:0]           out_y,

    // Completion pulses and FIFO occupancy flags.
    output wire                        window_done,
    output wire                        frame_done,

    output wire                        fifo_full,
    output wire                        fifo_empty
);

    // Handshake bridge from controller output to FIFO input.
    wire                        ctrl_out_valid;
    wire                        ctrl_out_ready;
    wire signed [ACC_BITS-1:0]  ctrl_result;
    wire                        ctrl_overflow;
    wire [X_BITS-1:0]           ctrl_x;
    wire [Y_BITS-1:0]           ctrl_y;

    conv_controller #(
        .IMG_WIDTH     (IMG_WIDTH),
        .IMG_HEIGHT    (IMG_HEIGHT),
        .PIXEL_BITS    (PIXEL_BITS),
        .COEFF_BITS    (COEFF_BITS),
        .ACC_BITS      (ACC_BITS),
        .KERNEL_WIDTH  (KERNEL_WIDTH),
        .KERNEL_HEIGHT (KERNEL_HEIGHT),
        .STRIDE        (STRIDE),
        .X_BITS        (X_BITS),
        .Y_BITS        (Y_BITS),
        .TAP_COUNT     (TAP_COUNT),
        .TAP_BITS      (TAP_BITS),
        .OUT_WIDTH     (OUT_WIDTH),
        .OUT_HEIGHT    (OUT_HEIGHT)
    ) u_conv_controller (
        .clk          (clk),
        .rst          (rst),

        .in_valid     (in_valid),
        .in_ready     (in_ready),
        .in_pixel     (in_pixel),

        .coeff_addr   (coeff_addr),
        .coeff_data   (coeff_data),

        .out_valid    (ctrl_out_valid),
        .out_ready    (ctrl_out_ready),
        .out_result   (ctrl_result),
        .out_overflow (ctrl_overflow),

        .out_x        (ctrl_x),
        .out_y        (ctrl_y),

        .window_done  (window_done),
        .frame_done   (frame_done)
    );

    // Backpressure from the FIFO gates controller completion.
    conv_output_buffer #(
        .DATA_BITS     (ACC_BITS),
        .X_BITS        (X_BITS),
        .Y_BITS        (Y_BITS),
        .OUTPUT_WIDTH  (OUT_WIDTH),
        .OUTPUT_HEIGHT (OUT_HEIGHT),
        .FIFO_DEPTH    (FIFO_DEPTH)
    ) u_output_buffer (
        .clk          (clk),
        .rst          (rst),

        .in_valid     (ctrl_out_valid),
        .in_ready     (ctrl_out_ready),
        .in_result    (ctrl_result),
        .in_overflow  (ctrl_overflow),
        .in_x         (ctrl_x),
        .in_y         (ctrl_y),

        .out_valid    (out_valid),
        .out_ready    (out_ready),
        .out_result   (out_result),
        .out_overflow (out_overflow),
        .out_x        (out_x),
        .out_y        (out_y),

        .full         (fifo_full),
        .empty        (fifo_empty)
    );

endmodule
