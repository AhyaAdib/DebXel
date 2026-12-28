`timescale 1ns/1ps

`include "dxl_tinycnn_config.vh"

module cnn_param_manager #(
    parameter string WEIGHT_INIT_FILE = "cnn_weights.hex",
    parameter string BIAS_INIT_FILE   = "cnn_biases.hex"
)(
    input  logic clk,
    input  logic rst,

    // Layer selection
    input  logic [
        (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS)-1 : 0
    ] layer_idx,

    // 0 = weight, 1 = bias
    input  logic param_is_bias,

    // Layer-local address
    input  logic [
        (
            ((`CNN_TOTAL_WEIGHTS > `CNN_TOTAL_BIASES) ? `CNN_TOTAL_WEIGHTS : `CNN_TOTAL_BIASES) > 1
        ) ? (
            $clog2((`CNN_TOTAL_WEIGHTS > `CNN_TOTAL_BIASES) ? `CNN_TOTAL_WEIGHTS : `CNN_TOTAL_BIASES) - 1
        ) : 0
    ] local_addr,

    input  logic rd_en,

    // Parameter output (sign-extended to max(WEIGHT_BITS, BIAS_BITS))
    output logic signed [
        (
            ((`CNN_WEIGHT_BITS > `CNN_BIAS_BITS) ? `CNN_WEIGHT_BITS : `CNN_BIAS_BITS) - 1
        ) : 0
    ] param_data,

    output logic param_valid,
    output logic param_error
);

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned WEIGHT_BITS = `CNN_WEIGHT_BITS;
    localparam int unsigned BIAS_BITS   = `CNN_BIAS_BITS;
    localparam int unsigned PARAM_BITS  = (WEIGHT_BITS > BIAS_BITS) ? WEIGHT_BITS : BIAS_BITS;

    localparam int unsigned WEIGHT_DEPTH = (`CNN_TOTAL_WEIGHTS > 0) ? `CNN_TOTAL_WEIGHTS : 1;
    localparam int unsigned BIAS_DEPTH   = (`CNN_TOTAL_BIASES   > 0) ? `CNN_TOTAL_BIASES   : 1;
    localparam int unsigned MAX_DEPTH    = (WEIGHT_DEPTH > BIAS_DEPTH) ? WEIGHT_DEPTH : BIAS_DEPTH;

    localparam int unsigned WEIGHT_ADDR_W = (WEIGHT_DEPTH > 1) ? $clog2(WEIGHT_DEPTH) : 1;
    localparam int unsigned BIAS_ADDR_W   = (BIAS_DEPTH   > 1) ? $clog2(BIAS_DEPTH)   : 1;
    localparam int unsigned ADDR_W        = (MAX_DEPTH    > 1) ? $clog2(MAX_DEPTH)    : 1;

    localparam int unsigned LAYER_COUNT = (CNN_LAYER_COUNT > 0) ? CNN_LAYER_COUNT : 1;
    localparam int unsigned LAYER_IDX_W = (LAYER_COUNT > 1) ? $clog2(LAYER_COUNT) : 1;

    // Global memory addresses
    logic [WEIGHT_ADDR_W-1:0] global_weight_addr;
    logic [BIAS_ADDR_W-1:0]   global_bias_addr;

    logic weight_rd_en;
    logic bias_rd_en;
    logic address_valid;

    // ROM outputs
    logic signed [WEIGHT_BITS-1:0] weight_data;
    logic signed [BIAS_BITS-1:0]   bias_data;
    logic weight_valid;
    logic bias_valid;

    // Pipeline state aligned to 1-cycle ROM read
    logic pending_is_bias;
    logic pending_req_valid;
    logic pending_req_error;

    // Layer base address helpers
    function automatic logic [WEIGHT_ADDR_W-1:0] get_weight_base(
        input int unsigned index
    );
        int unsigned base;
        begin
            base = 0;
            for (int unsigned i = 0; i < LAYER_COUNT; i++) begin
                if (i < index) begin
                    base = base + CNN_LAYER_WEIGHT_CNT[i];
                end
            end
            return WEIGHT_ADDR_W'(base);
        end
    endfunction

    function automatic logic [BIAS_ADDR_W-1:0] get_bias_base(
        input int unsigned index
    );
        int unsigned base;
        begin
            base = 0;
            for (int unsigned i = 0; i < LAYER_COUNT; i++) begin
                if (i < index) begin
                    base = base + CNN_LAYER_BIAS_CNT[i];
                end
            end
            return BIAS_ADDR_W'(base);
        end
    endfunction

    // Address translation & bounds checking
    always_comb begin
        global_weight_addr = '0;
        global_bias_addr   = '0;
        weight_rd_en       = 1'b0;
        bias_rd_en         = 1'b0;
        address_valid      = 1'b0;

        if (rd_en && (int'(layer_idx) < int'(LAYER_COUNT))) begin
            if (!param_is_bias) begin
                if (int'(local_addr) < int'(CNN_LAYER_WEIGHT_CNT[layer_idx])) begin
                    global_weight_addr = get_weight_base(layer_idx) + WEIGHT_ADDR_W'(local_addr);
                    weight_rd_en       = 1'b1;
                    address_valid      = 1'b1;
                end
            end else begin
                if (int'(local_addr) < int'(CNN_LAYER_BIAS_CNT[layer_idx])) begin
                    global_bias_addr = get_bias_base(layer_idx) + BIAS_ADDR_W'(local_addr);
                    bias_rd_en       = 1'b1;
                    address_valid    = 1'b1;
                end
            end
        end
    end

    // Physical ROM
    cnn_param_rom #(
        .WEIGHT_INIT_FILE(WEIGHT_INIT_FILE),
        .BIAS_INIT_FILE(BIAS_INIT_FILE)
    ) u_param_rom (
        .clk(clk),
        .rst(rst),

        .weight_rd_en(weight_rd_en),
        .weight_addr(global_weight_addr),
        .weight_data(weight_data),
        .weight_valid(weight_valid),

        .bias_rd_en(bias_rd_en),
        .bias_addr(global_bias_addr),
        .bias_data(bias_data),
        .bias_valid(bias_valid)
    );

    // Synchronous response alignment
    always_ff @(posedge clk) begin
        if (rst) begin
            pending_is_bias   <= 1'b0;
            pending_req_valid <= 1'b0;
            pending_req_error <= 1'b0;
        end else begin
            pending_is_bias   <= param_is_bias && address_valid;
            pending_req_valid <= address_valid;
            pending_req_error <= rd_en && !address_valid;
        end
    end

    // Sign-extended parameter output & handshake
    always_comb begin
        logic signed [PARAM_BITS-1:0] ext_weight;
        logic signed [PARAM_BITS-1:0] ext_bias;

        if (PARAM_BITS > WEIGHT_BITS) begin
            ext_weight = {{(PARAM_BITS - WEIGHT_BITS){weight_data[WEIGHT_BITS-1]}}, weight_data};
        end else begin
            ext_weight = weight_data[PARAM_BITS-1:0];
        end

        if (PARAM_BITS > BIAS_BITS) begin
            ext_bias = {{(PARAM_BITS - BIAS_BITS){bias_data[BIAS_BITS-1]}}, bias_data};
        end else begin
            ext_bias = bias_data[PARAM_BITS-1:0];
        end

        if (pending_is_bias) begin
            param_data  = ext_bias;
            param_valid = pending_req_valid && bias_valid;
        end else begin
            param_data  = ext_weight;
            param_valid = pending_req_valid && weight_valid;
        end

        param_error = pending_req_error;
    end

endmodule
