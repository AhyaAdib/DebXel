`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_multilayer_controller
    import dxl_tinycnn_config_pkg::*;
#(
    parameter int unsigned ACT_BITS = `CNN_ACT_BITS,
    parameter int unsigned ACC_BITS = `CNN_ACC_BITS,

    parameter int unsigned LAYER_IDX_BITS =
        (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1,

    parameter int unsigned FEATURE_ADDR_BITS = 16,

    parameter int unsigned PARAM_ADDR_BITS =
        (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1,

    parameter string WEIGHT_INIT_FILE = "param/cnn_weights.hex",
    parameter string BIAS_INIT_FILE   = "param/cnn_biases.hex"
) (
    input  logic                         clk,
    input  logic                         rst,

    // Sequence control
    input  logic                         start,
    input  logic [LAYER_IDX_BITS-1:0]    start_layer_idx,

    output logic                         busy,
    output logic                         sequence_done,
    output logic                         boundary_wait,
    output logic                         layer_error,
    output logic                         mem_error,
    output logic                         layer_overflow,

    output logic [LAYER_IDX_BITS-1:0]    active_layer_idx,

    // Initial input-image preload interface (writes into Bank A while idle)
    input  logic                         input_load_en,
    input  logic [FEATURE_ADDR_BITS-1:0] input_load_addr,
    input  logic signed [ACT_BITS-1:0]   input_load_data,
    output logic                         input_load_ready
);

    // Scheduler & engine signals
    logic scheduler_busy;
    logic scheduler_conv_start;
    logic scheduler_src_bank;
    logic scheduler_dst_bank;
    logic scheduler_done;
    logic scheduler_boundary_wait;
    logic scheduler_error;

    logic conv_busy;
    logic conv_done;
    logic conv_error;
    logic conv_overflow;

    // Feature buffer signals
    logic                          feature_rd_en;
    logic [FEATURE_ADDR_BITS-1:0]  feature_rd_addr;
    logic signed [ACT_BITS-1:0]    feature_rd_data;
    logic                          feature_rd_valid;

    logic                          feature_wr_en;
    logic                          feature_wr_ready;
    logic [FEATURE_ADDR_BITS-1:0]  feature_wr_addr;
    logic signed [ACT_BITS-1:0]    feature_wr_data;

    logic                          buffer_wr_en;
    logic                          buffer_wr_ready;
    logic                          buffer_wr_bank;
    logic [FEATURE_ADDR_BITS-1:0]  buffer_wr_addr;
    logic signed [ACT_BITS-1:0]    buffer_wr_data;
    logic                          buffer_wr_error;
    logic                          buffer_rd_error;

    // Parameter manager signals
    logic [LAYER_IDX_BITS-1:0]     param_layer_idx;
    logic                          param_is_bias;
    logic [PARAM_ADDR_BITS-1:0]    param_local_addr;
    logic                          param_rd_en;

    logic signed [ACC_BITS-1:0]    param_data;
    logic                          param_valid;
    logic                          param_error;

    // Layer scheduler
    cnn_layer_scheduler #(
        .LAYER_IDX_BITS(LAYER_IDX_BITS)
    ) u_layer_scheduler (
        .clk              (clk),
        .rst              (rst),
        .start            (start),
        .start_layer_idx  (start_layer_idx),
        .conv_done        (conv_done),
        .conv_error       (conv_error),
        .conv_start       (scheduler_conv_start),
        .active_layer_idx (active_layer_idx),
        .src_bank         (scheduler_src_bank),
        .dst_bank         (scheduler_dst_bank),
        .busy             (scheduler_busy),
        .sequence_done    (scheduler_done),
        .boundary_wait    (scheduler_boundary_wait),
        .layer_error      (scheduler_error)
    );

    assign busy          = scheduler_busy;
    assign sequence_done = scheduler_done;
    assign boundary_wait = scheduler_boundary_wait;
    assign mem_error     = buffer_rd_error || buffer_wr_error;
    assign layer_error   = scheduler_error || mem_error;

    // Convolution engine 
    cnn_conv_engine #(
        .ACT_BITS          (ACT_BITS),
        .ACC_BITS          (ACC_BITS),
        .LAYER_IDX_BITS    (LAYER_IDX_BITS),
        .PARAM_ADDR_BITS   (PARAM_ADDR_BITS),
        .FEATURE_ADDR_BITS (FEATURE_ADDR_BITS)
    ) u_conv_engine (
        .clk              (clk),
        .rst              (rst),
        .start            (scheduler_conv_start),
        .layer_idx        (active_layer_idx),
        .busy             (conv_busy),
        .layer_done       (conv_done),
        .layer_error      (conv_error),
        .layer_overflow   (conv_overflow),
        .feature_rd_en    (feature_rd_en),
        .feature_rd_addr  (feature_rd_addr),
        .feature_rd_data  (feature_rd_data),
        .feature_rd_valid (feature_rd_valid),
        .feature_wr_en    (feature_wr_en),
        .feature_wr_ready (feature_wr_ready),
        .feature_wr_addr  (feature_wr_addr),
        .feature_wr_data  (feature_wr_data),
        .param_layer_idx  (param_layer_idx),
        .param_is_bias    (param_is_bias),
        .param_local_addr (param_local_addr),
        .param_rd_en      (param_rd_en),
        .param_data       (param_data),
        .param_valid      (param_valid),
        .param_error      (param_error)
    );

    // Parameter manager 
    cnn_param_manager #(
        .WEIGHT_INIT_FILE (WEIGHT_INIT_FILE),
        .BIAS_INIT_FILE   (BIAS_INIT_FILE)
    ) u_param_manager (
        .clk           (clk),
        .rst           (rst),
        .layer_idx     (param_layer_idx),
        .param_is_bias (param_is_bias),
        .local_addr    (param_local_addr),
        .rd_en         (param_rd_en),
        .param_data    (param_data),
        .param_valid   (param_valid),
        .param_error   (param_error)
    );

    // Dual-bank feature buffer arbitration (loop-free)
    always_comb begin
        buffer_wr_en   = 1'b0;
        buffer_wr_bank = scheduler_dst_bank;
        buffer_wr_addr = feature_wr_addr;
        buffer_wr_data = feature_wr_data;

        if (input_load_en) begin
            buffer_wr_bank = 1'b0; // Preload targets Bank A
            buffer_wr_addr = input_load_addr;
            buffer_wr_data = input_load_data;
            buffer_wr_en   = input_load_ready;
        end else if (feature_wr_en) begin
            buffer_wr_bank = scheduler_dst_bank;
            buffer_wr_addr = feature_wr_addr;
            buffer_wr_data = feature_wr_data;
            buffer_wr_en   = buffer_wr_ready;
        end
    end

    assign input_load_ready = !scheduler_busy && !start && buffer_wr_ready;
    assign feature_wr_ready = buffer_wr_ready && !input_load_en;

    cnn_feature_buffer #(
        .DATA_BITS (ACT_BITS),
        .ADDR_BITS (FEATURE_ADDR_BITS),
        .BANK_BITS (1)
    ) u_feature_buffer (
        .clk      (clk),
        .rst      (rst),
        .rd_en    (feature_rd_en),
        .rd_bank  (scheduler_src_bank),
        .rd_addr  (feature_rd_addr),
        .rd_data  (feature_rd_data),
        .rd_valid (feature_rd_valid),
        .rd_error (buffer_rd_error),
        .wr_en    (buffer_wr_en),
        .wr_bank  (buffer_wr_bank),
        .wr_addr  (buffer_wr_addr),
        .wr_data  (buffer_wr_data),
        .wr_ready (buffer_wr_ready),
        .wr_error (buffer_wr_error)
    );

    // Sticky sequence overflow accumulator
    always_ff @(posedge clk) begin
        if (rst) begin
            layer_overflow <= 1'b0;
        end else if (start) begin
            layer_overflow <= 1'b0;
        end else if (conv_overflow) begin
            layer_overflow <= 1'b1;
        end
    end
endmodule
