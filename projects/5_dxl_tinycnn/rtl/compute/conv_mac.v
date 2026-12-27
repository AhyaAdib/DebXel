`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module conv_mac #(
    parameter integer PIXEL_BITS = `IMG_PIXEL_BITS,
    parameter integer COEFF_BITS = `CONVOLUTION_COEFF_BITS,
    parameter integer ACC_BITS   = `CONVOLUTION_ACCUMULATOR_BITS
)(
    input  wire                         clk,
    input  wire                         rst,

    input  wire                         in_valid,
    output wire                         in_ready,

    input  wire [PIXEL_BITS-1:0]        in_pixel,
    input  wire signed [COEFF_BITS-1:0] in_coeff,

    input  wire                         in_first,
    input  wire                         in_last,

    output reg                          out_valid,
    input  wire                         out_ready,

    output reg signed [ACC_BITS-1:0]    out_result,
    output reg                          out_overflow
);

    // Width configuration
    localparam integer PIXEL_OPERAND_BITS = PIXEL_BITS + 1;
    localparam integer COEFF_OPERAND_BITS = COEFF_BITS + 1;

    localparam integer FULL_PRODUCT_BITS =
        PIXEL_OPERAND_BITS + COEFF_OPERAND_BITS;

    localparam integer EXT_BITS =
        (ACC_BITS > FULL_PRODUCT_BITS) ?
        (ACC_BITS + 1) : (FULL_PRODUCT_BITS + 1);

    // Internal registers
    reg signed [ACC_BITS-1:0] accumulator;

    reg signed [PIXEL_OPERAND_BITS-1:0] pixel_operand;
    reg signed [COEFF_OPERAND_BITS-1:0] coeff_operand;

    reg signed [FULL_PRODUCT_BITS-1:0] product;

    reg signed [EXT_BITS-1:0] extended_product;
    reg signed [EXT_BITS-1:0] accumulator_extended;
    reg signed [EXT_BITS-1:0] sum_extended;

    reg overflow_accum;

    wire input_transfer;
    wire acc_overflow_now;
    wire next_overflow_accum;

    // Input handshake
    assign in_ready = !out_valid || out_ready;
    assign input_transfer = in_valid && in_ready;

    // Operand preparation and multiplication
    always @(*) begin
        pixel_operand = $signed({1'b0, in_pixel});
        coeff_operand = $signed({in_coeff[COEFF_BITS-1], in_coeff});

        product =
            $signed({
                {(FULL_PRODUCT_BITS-PIXEL_OPERAND_BITS){pixel_operand[PIXEL_OPERAND_BITS-1]}},
                pixel_operand
            }) *
            $signed({
                {(FULL_PRODUCT_BITS-COEFF_OPERAND_BITS){coeff_operand[COEFF_OPERAND_BITS-1]}},
                coeff_operand
            });
    end

    // Sign extension
    always @(*) begin
        extended_product = {
            {(EXT_BITS-FULL_PRODUCT_BITS){product[FULL_PRODUCT_BITS-1]}},
            product
        };

        accumulator_extended = {
            {(EXT_BITS-ACC_BITS){accumulator[ACC_BITS-1]}},
            accumulator
        };
    end

    // Accumulation
    always @(*) begin
        if (in_first)
            sum_extended = extended_product;
        else
            sum_extended = accumulator_extended + extended_product;
    end

    // Overflow detection
    assign acc_overflow_now =
        (sum_extended[EXT_BITS-1:ACC_BITS] !=
         {(EXT_BITS-ACC_BITS){sum_extended[ACC_BITS-1]}});

    assign next_overflow_accum =
        in_first ? acc_overflow_now :
                   (overflow_accum | acc_overflow_now);

    // Sequential control
    always @(posedge clk) begin
        if (rst) begin
            accumulator    <= {ACC_BITS{1'b0}};
            out_result     <= {ACC_BITS{1'b0}};
            out_valid      <= 1'b0;
            out_overflow   <= 1'b0;
            overflow_accum <= 1'b0;
        end else begin

            if (out_valid && out_ready)
                out_valid <= 1'b0;

            if (input_transfer) begin
                accumulator <= sum_extended[ACC_BITS-1:0];

                if (in_last) begin
                    out_result     <= sum_extended[ACC_BITS-1:0];
                    out_overflow   <= next_overflow_accum;
                    out_valid      <= 1'b1;
                    overflow_accum <= 1'b0;
                end else begin
                    overflow_accum <= next_overflow_accum;
                end
            end
        end
    end

endmodule
