`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_param_manager
  import dxl_tinycnn_config_pkg::*;
#(
    parameter string WEIGHT_INIT_FILE = "rtl/memory/param/cnn_weights.hex",
    parameter string BIAS_INIT_FILE   = "rtl/memory/param/cnn_biases.hex",

    localparam int unsigned MAX_DEPTH    = (`CNN_TOTAL_WEIGHTS > `CNN_TOTAL_BIASES) ? `CNN_TOTAL_WEIGHTS : `CNN_TOTAL_BIASES,
    localparam int unsigned LAYER_IDX_W  = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1,
    localparam int unsigned LOCAL_ADDR_W = (MAX_DEPTH > 1) ? $clog2(MAX_DEPTH) : 1,
    localparam int unsigned PARAM_BITS   = (`CNN_WEIGHT_BITS > `CNN_BIAS_BITS) ? `CNN_WEIGHT_BITS : `CNN_BIAS_BITS
) (
    input  logic                           clk,
    input  logic                           rst,
    input  logic        [LAYER_IDX_W-1:0]  layer_idx,
    input  logic                           param_is_bias, // 0: weight, 1: bias
    input  logic        [LOCAL_ADDR_W-1:0] local_addr,
    input  logic                           rd_en,
    output logic signed [PARAM_BITS-1:0]   param_data,
    output logic                           param_valid,
    output logic                           param_error
);

    localparam int unsigned WEIGHT_BITS   = `CNN_WEIGHT_BITS;
    localparam int unsigned BIAS_BITS     = `CNN_BIAS_BITS;
    localparam int unsigned LAYER_COUNT   = CNN_LAYER_COUNT;
    localparam int unsigned WEIGHT_DEPTH  = `CNN_TOTAL_WEIGHTS;
    localparam int unsigned BIAS_DEPTH    = `CNN_TOTAL_BIASES;
    localparam int unsigned WEIGHT_ADDR_W = (WEIGHT_DEPTH > 1) ? $clog2(WEIGHT_DEPTH) : 1;
    localparam int unsigned BIAS_ADDR_W   = (BIAS_DEPTH > 1) ? $clog2(BIAS_DEPTH) : 1;

    // ROM control & addressing
    logic [WEIGHT_ADDR_W-1:0] global_weight_addr;
    logic [BIAS_ADDR_W-1:0]   global_bias_addr;
    logic                     weight_rd_en;
    logic                     bias_rd_en;
    logic                     address_valid;

    // ROM response
    logic signed [WEIGHT_BITS-1:0] weight_data;
    logic signed [BIAS_BITS-1:0]   bias_data;
    logic                          weight_valid;
    logic                          bias_valid;

    // Request pipeline
    logic pending_is_bias;
    logic pending_req_valid;
    logic pending_req_error;

    // Base address helpers
    function automatic logic [WEIGHT_ADDR_W-1:0] get_weight_base(input int unsigned index);
        int unsigned base = 0;
        for (int unsigned i = 0; i < LAYER_COUNT; i++) begin
            if (i < index) base += CNN_LAYER_WEIGHT_CNT[i];
        end
        return WEIGHT_ADDR_W'(base);
    endfunction

    function automatic logic [BIAS_ADDR_W-1:0] get_bias_base(input int unsigned index);
        int unsigned base = 0;
        for (int unsigned i = 0; i < LAYER_COUNT; i++) begin
            if (i < index) base += CNN_LAYER_BIAS_CNT[i];
        end
        return BIAS_ADDR_W'(base);
    endfunction

    // Layer-local to global address translation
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
                    address_valid      = 1'b1;
                end
            end
        end
    end

    // Parameter ROM
    cnn_param_rom #(
        .WEIGHT_INIT_FILE (WEIGHT_INIT_FILE),
        .BIAS_INIT_FILE   (BIAS_INIT_FILE)
    ) u_param_rom (
        .clk          (clk),
        .rst          (rst),
        .weight_rd_en (weight_rd_en),
        .weight_addr  (global_weight_addr),
        .weight_data  (weight_data),
        .weight_valid (weight_valid),
        .bias_rd_en   (bias_rd_en),
        .bias_addr    (global_bias_addr),
        .bias_data    (bias_data),
        .bias_valid   (bias_valid)
    );

    // Sync request status with 1-cycle ROM latency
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

    // Output mux (sign-extended width cast to PARAM_BITS + X-flag on ROM data)
    always_comb begin
        param_data  = '0;
        param_valid = 1'b0;
        param_error = pending_req_error;

        if (pending_req_valid) begin
            if (pending_is_bias) begin
                param_valid = bias_valid;
                if (bias_valid) begin
                    if (^bias_data === 1'bx) begin
                        param_error = 1'b1;
                        param_data  = '0;
                    end else begin
                        param_data = PARAM_BITS'($signed(bias_data));
                    end
                end
            end else begin
                param_valid = weight_valid;
                if (weight_valid) begin
                    if (^weight_data === 1'bx) begin
                        param_error = 1'b1;
                        param_data  = '0;
                    end else begin
                        param_data = PARAM_BITS'($signed(weight_data));
                    end
                end
            end
        end
    end

endmodule
