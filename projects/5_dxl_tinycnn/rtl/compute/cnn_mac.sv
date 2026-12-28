`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_mac #(
    parameter int unsigned ACT_BITS     = `CNN_ACT_BITS,
    parameter int unsigned WEIGHT_BITS  = `CNN_WEIGHT_BITS,
    parameter int unsigned ACC_BITS     = `CNN_ACC_BITS,
    parameter int unsigned FRAC_BITS    = `CNN_FRAC_BITS,
    parameter int unsigned PRODUCT_BITS = ACT_BITS + WEIGHT_BITS,
    parameter int unsigned SUM_BITS     = ACC_BITS + 2
) (
    input  logic                          clk,
    input  logic                          rst,

    // Input interface
    input  logic                          in_valid,
    output logic                          in_ready,
    input  logic signed [ACT_BITS-1:0]    activation_in,
    input  logic signed [WEIGHT_BITS-1:0] weight_in,
    input  logic                          in_first,
    input  logic                          in_last,
    input  logic                          bias_enable, // Added when in_last && bias_enable
    input  logic signed [ACC_BITS-1:0]    bias_in,

    // Output interface
    output logic                          out_valid,
    input  logic                          out_ready,
    output logic signed [ACC_BITS-1:0]    out_accumulator, // Raw Q14 result
    output logic signed [ACT_BITS-1:0]    out_result,      // Requantized Q7 result
    output logic                          out_overflow     // Accumulator or quantization overflow
);

    // Accumulator saturation limits
    localparam logic signed [SUM_BITS-1:0] ACC_MAX = {{(SUM_BITS-ACC_BITS+1){1'b0}}, {(ACC_BITS-1){1'b1}}};
    localparam logic signed [SUM_BITS-1:0] ACC_MIN = {{(SUM_BITS-ACC_BITS){1'b1}}, 1'b1, {(ACC_BITS-1){1'b0}}};

    // Internal datapath & status
    logic signed [ACC_BITS-1:0]     accumulator;
    logic                           accumulator_overflow;
    logic signed [PRODUCT_BITS-1:0] product_comb;
    logic signed [SUM_BITS-1:0]     accumulator_ext;
    logic signed [SUM_BITS-1:0]     product_ext;
    logic signed [SUM_BITS-1:0]     bias_ext;
    logic signed [SUM_BITS-1:0]     sum_comb;
    logic signed [ACC_BITS-1:0]     saturated_sum;
    logic                           overflow_now;
    logic                           overflow_next;
    logic                           input_transfer;

    // Input handshake
    assign in_ready       = !out_valid || out_ready;
    assign input_transfer = in_valid && in_ready;

    // Signed multiply & sign extension
    always_comb begin
        product_comb    = $signed(activation_in) * $signed(weight_in);
        accumulator_ext = {{(SUM_BITS-ACC_BITS){accumulator[ACC_BITS-1]}}, accumulator};
        product_ext     = {{(SUM_BITS-PRODUCT_BITS){product_comb[PRODUCT_BITS-1]}}, product_comb};
        bias_ext        = {{(SUM_BITS-ACC_BITS){bias_in[ACC_BITS-1]}}, bias_in};
    end

    // Accumulation and conditional bias addition
    always_comb begin
        sum_comb = in_first ? product_ext : (accumulator_ext + product_ext);
        if (in_last && bias_enable)
            sum_comb = sum_comb + bias_ext;
    end

    // Signed accumulator saturation
    always_comb begin
        overflow_now = 1'b0;

        if (sum_comb > ACC_MAX) begin
            saturated_sum = {1'b0, {(ACC_BITS-1){1'b1}}};
            overflow_now  = 1'b1;
        end else if (sum_comb < ACC_MIN) begin
            saturated_sum = {1'b1, {(ACC_BITS-1){1'b0}}};
            overflow_now  = 1'b1;
        end else begin
            saturated_sum = sum_comb[ACC_BITS-1:0];
        end

        overflow_next = in_first ? overflow_now : (accumulator_overflow | overflow_now);
    end

    // Requantization helper: round-to-nearest (ties away from zero) & saturate
    function automatic logic signed [ACT_BITS-1:0] requantize(
        input logic signed [ACC_BITS-1:0] value
    );
        logic signed [ACC_BITS+1:0] wide_value;
        logic signed [ACC_BITS+1:0] magnitude;
        logic signed [ACC_BITS+1:0] rounded_magnitude;
        logic signed [ACC_BITS+1:0] rounded_value;
        logic signed [ACC_BITS+1:0] act_max;
        logic signed [ACC_BITS+1:0] act_min;
        logic signed [ACC_BITS+1:0] round_offset;

        wide_value = {{2{value[ACC_BITS-1]}}, value};
        act_max    = (1 <<< (ACT_BITS-1)) - 1;
        act_min    = -(1 <<< (ACT_BITS-1));

        if (FRAC_BITS > 0) begin
            round_offset      = 1 <<< (FRAC_BITS-1);
            magnitude         = (wide_value < 0) ? -wide_value : wide_value;
            rounded_magnitude = (magnitude + round_offset) >>> FRAC_BITS;
            rounded_value     = (wide_value < 0) ? -rounded_magnitude : rounded_magnitude;
        end else begin
            rounded_value = wide_value;
        end

        if (rounded_value > act_max)
            return ACT_BITS'(act_max);
        else if (rounded_value < act_min)
            return ACT_BITS'(act_min);
        else
            return ACT_BITS'(rounded_value);
    endfunction

    // Quantization saturation check
    function automatic logic requantize_overflow(
        input logic signed [ACC_BITS-1:0] value
    );
        logic signed [ACC_BITS+1:0] wide_value;
        logic signed [ACC_BITS+1:0] magnitude;
        logic signed [ACC_BITS+1:0] rounded_magnitude;
        logic signed [ACC_BITS+1:0] rounded_value;
        logic signed [ACC_BITS+1:0] act_max;
        logic signed [ACC_BITS+1:0] act_min;
        logic signed [ACC_BITS+1:0] round_offset;

        wide_value = {{2{value[ACC_BITS-1]}}, value};
        act_max    = (1 <<< (ACT_BITS-1)) - 1;
        act_min    = -(1 <<< (ACT_BITS-1));

        if (FRAC_BITS > 0) begin
            round_offset      = 1 <<< (FRAC_BITS-1);
            magnitude         = (wide_value < 0) ? -wide_value : wide_value;
            rounded_magnitude = (magnitude + round_offset) >>> FRAC_BITS;
            rounded_value     = (wide_value < 0) ? -rounded_magnitude : rounded_magnitude;
        end else begin
            rounded_value = wide_value;
        end

        return (rounded_value > act_max) || (rounded_value < act_min);
    endfunction

    // Sequential MAC state & output register
    always_ff @(posedge clk) begin
        if (rst) begin
            accumulator          <= '0;
            accumulator_overflow <= 1'b0;
            out_accumulator      <= '0;
            out_result           <= '0;
            out_valid            <= 1'b0;
            out_overflow         <= 1'b0;
        end else begin
            if (out_valid && out_ready)
                out_valid <= 1'b0;

            if (input_transfer) begin
                accumulator          <= saturated_sum;
                accumulator_overflow <= overflow_next;

                if (in_last) begin
                    out_accumulator      <= saturated_sum;
                    out_result           <= requantize(saturated_sum);
                    out_valid            <= 1'b1;
                    out_overflow         <= overflow_next | requantize_overflow(saturated_sum);
                    accumulator_overflow <= 1'b0;
                end
            end
        end
    end

endmodule
