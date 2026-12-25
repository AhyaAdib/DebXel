`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module conv_line_buffer #(
    parameter integer IMG_WIDTH     = `IMG_WIDTH_INPUT,
    parameter integer IMG_HEIGHT    = `IMG_HEIGHT_INPUT,
    parameter integer PIXEL_BITS    = `IMG_PIXEL_BITS,
    parameter integer KERNEL_WIDTH  = `CONVOLUTION_KERNEL_WIDTH,
    parameter integer KERNEL_HEIGHT = `CONVOLUTION_KERNEL_HEIGHT,
    parameter integer STRIDE        = `CONVOLUTION_STRIDE,

    // Coordinate widths follow the effective module parameters.
    parameter integer X_BITS = (IMG_WIDTH > 1) ? $clog2(IMG_WIDTH) : 1,
    parameter integer Y_BITS = (IMG_HEIGHT > 1) ? $clog2(IMG_HEIGHT) : 1
)(
    input wire clk,
    input wire rst,

    input wire in_valid,
    output wire in_ready,
    input wire [PIXEL_BITS-1:0] in_pixel,

    output reg out_valid,
    input wire out_ready,
    output reg [(KERNEL_WIDTH * KERNEL_HEIGHT * PIXEL_BITS)-1:0] out_window,

    output reg [X_BITS-1:0] out_x,
    output reg [Y_BITS-1:0] out_y
);

    localparam integer LINE_COUNT =
        (KERNEL_HEIGHT > 1) ? (KERNEL_HEIGHT - 1) : 1;

    localparam integer WINDOW_SIZE =
        KERNEL_WIDTH * KERNEL_HEIGHT;

    // Line buffers store prior rows; window_shift stays in registers for parallel tap access.
    reg [PIXEL_BITS-1:0] line_mem [0:(LINE_COUNT * IMG_WIDTH)-1];
    reg [PIXEL_BITS-1:0] window_shift [0:WINDOW_SIZE-1];

    reg [X_BITS-1:0] pixel_x;
    reg [Y_BITS-1:0] pixel_y;

    wire input_transfer;
    wire window_available;

    integer r;
    integer c;

    // Input handshake.
    assign in_ready = !out_valid || out_ready;
    assign input_transfer = in_valid && in_ready;

    // Window availability for valid convolution without padding.
    assign window_available =
        (pixel_x >= KERNEL_WIDTH - 1) &&
        (pixel_y >= KERNEL_HEIGHT - 1) &&
        (((pixel_x - (KERNEL_WIDTH - 1)) % STRIDE) == 0) &&
        (((pixel_y - (KERNEL_HEIGHT - 1)) % STRIDE) == 0);

    always @(posedge clk) begin
        if (rst) begin
            pixel_x    <= {X_BITS{1'b0}};
            pixel_y    <= {Y_BITS{1'b0}};

            out_x      <= {X_BITS{1'b0}};
            out_y      <= {Y_BITS{1'b0}};
            out_window <= {(KERNEL_WIDTH * KERNEL_HEIGHT * PIXEL_BITS){1'b0}};

            out_valid  <= 1'b0;
        end else begin
            // Release output after a successful handshake.
            if (out_valid && out_ready)
                out_valid <= 1'b0;

            if (input_transfer) begin
                // Vertical line-buffer update.
                if (KERNEL_HEIGHT > 1) begin
                    for (r = KERNEL_HEIGHT - 2; r > 0; r = r - 1) begin
                        line_mem[(r * IMG_WIDTH) + pixel_x] <=
                            line_mem[((r - 1) * IMG_WIDTH) + pixel_x];
                    end
                    line_mem[pixel_x] <= in_pixel;
                end

                // Horizontal window shift.
                for (r = 0; r < KERNEL_HEIGHT; r = r + 1) begin
                    for (c = 0; c < KERNEL_WIDTH - 1; c = c + 1) begin
                        window_shift[(r * KERNEL_WIDTH) + c] <=
                            window_shift[(r * KERNEL_WIDTH) + c + 1];
                    end

                    if (r < KERNEL_HEIGHT - 1) begin
                        window_shift[(r * KERNEL_WIDTH) + KERNEL_WIDTH - 1] <=
                            line_mem[((KERNEL_HEIGHT - 2 - r) * IMG_WIDTH) + pixel_x];
                    end else begin
                        window_shift[(r * KERNEL_WIDTH) + KERNEL_WIDTH - 1] <=
                            in_pixel;
                    end
                end

                // Output window generation.
                if (window_available) begin
                    for (r = 0; r < KERNEL_HEIGHT; r = r + 1) begin
                        for (c = 0; c < KERNEL_WIDTH; c = c + 1) begin
                            if (c == KERNEL_WIDTH - 1) begin
                                if (r < KERNEL_HEIGHT - 1) begin
                                    out_window[
                                        ((r * KERNEL_WIDTH + c) * PIXEL_BITS)
                                        +: PIXEL_BITS
                                    ] <=
                                        line_mem[
                                            ((KERNEL_HEIGHT - 2 - r) * IMG_WIDTH)
                                            + pixel_x
                                        ];
                                end else begin
                                    out_window[
                                        ((r * KERNEL_WIDTH + c) * PIXEL_BITS)
                                        +: PIXEL_BITS
                                    ] <= in_pixel;
                                end
                            end else begin
                                out_window[
                                    ((r * KERNEL_WIDTH + c) * PIXEL_BITS)
                                    +: PIXEL_BITS
                                ] <=
                                    window_shift[(r * KERNEL_WIDTH) + c + 1];
                            end
                        end
                    end

                    out_valid <= 1'b1;
                    out_x     <= (pixel_x - KERNEL_WIDTH + 1) / STRIDE;
                    out_y     <= (pixel_y - KERNEL_HEIGHT + 1) / STRIDE;
                end

                // Input raster coordinates.
                if (pixel_x == IMG_WIDTH - 1) begin
                    pixel_x <= {X_BITS{1'b0}};
                    if (pixel_y == IMG_HEIGHT - 1)
                        pixel_y <= {Y_BITS{1'b0}};
                    else
                        pixel_y <= pixel_y + {{(Y_BITS-1){1'b0}}, 1'b1};
                end else begin
                    pixel_x <= pixel_x + {{(X_BITS-1){1'b0}}, 1'b1};
                end
            end
        end
    end
endmodule
