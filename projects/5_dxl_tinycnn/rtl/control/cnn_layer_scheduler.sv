`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_layer_scheduler
    import dxl_tinycnn_config_pkg::*;
#(
    parameter int unsigned LAYER_IDX_BITS =
        (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1
) (
    input  logic                      clk,
    input  logic                      rst,

    // Sequence request
    input  logic                      start,
    input  logic                      resume_after_pool,
    input  logic                      pooled_bank,
    input  logic [LAYER_IDX_BITS-1:0] start_layer_idx,

    // Convolution engine status
    input  logic                      conv_done,
    input  logic                      conv_error,

    // Convolution engine command
    output logic                      conv_start,
    output logic [LAYER_IDX_BITS-1:0] active_layer_idx,

    // Feature memory bank ownership (0: Bank A, 1: Bank B)
    output logic                      src_bank,
    output logic                      dst_bank,

    // Scheduler status
    output logic                      busy,
    output logic                      sequence_done,
    output logic                      boundary_wait,
    output logic                      classifier_ready,
    output logic                      layer_error
);

    localparam int unsigned CONV2D_TYPE  = 1;
    localparam int unsigned POOL_MAXPOOL = 1;

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_LAUNCH,
        ST_WAIT,
        ST_ERROR
    } state_t;

    state_t state;

    int unsigned current_layer;

    cnn_layer_cfg_t start_cfg;
    cnn_layer_cfg_t current_cfg;
    cnn_layer_cfg_t next_cfg;

    logic next_layer_exists;
    logic next_layer_is_conv;
    logic current_needs_pool;
    logic next_layer_compatible;

    always_comb begin
        start_cfg   = get_layer_cfg(int'(start_layer_idx));
        current_cfg = get_layer_cfg(current_layer);
        next_cfg    = '0;

        next_layer_exists = (current_layer + 1) < CNN_LAYER_COUNT;
        if (next_layer_exists)
            next_cfg = get_layer_cfg(current_layer + 1);

        next_layer_is_conv = next_layer_exists && (next_cfg.layer_type == CONV2D_TYPE);
        current_needs_pool = (current_cfg.pool_type == POOL_MAXPOOL);

        // Direct conv-to-conv continuation requires no pooling on the current layer
        // and matching pre-pool convolution output vs. next-layer input geometry.
        next_layer_compatible =
            !current_needs_pool &&
            next_layer_is_conv &&
            (current_cfg.conv_h == next_cfg.in_h) &&
            (current_cfg.conv_w == next_cfg.in_w) &&
            (current_cfg.out_ch == next_cfg.in_ch);
    end

    assign active_layer_idx = LAYER_IDX_BITS'(current_layer);

    always_ff @(posedge clk) begin
        if (rst) begin
            state            <= ST_IDLE;
            current_layer    <= 0;
            src_bank         <= 1'b0;
            dst_bank         <= 1'b1;
            conv_start       <= 1'b0;
            busy             <= 1'b0;
            sequence_done    <= 1'b0;
            boundary_wait    <= 1'b0;
            classifier_ready <= 1'b0;
            layer_error      <= 1'b0;
        end else begin
            // Single-cycle control/status pulses
            conv_start       <= 1'b0;
            sequence_done    <= 1'b0;
            classifier_ready <= 1'b0;
            layer_error      <= 1'b0;

            unique case (state)
                ST_IDLE: begin
                    busy <= 1'b0;

                    if (start) begin
                        boundary_wait <= 1'b0;

                        if ((int'(start_layer_idx) >= int'(CNN_LAYER_COUNT)) ||
                            (start_cfg.layer_type != CONV2D_TYPE)) begin
                            busy        <= 1'b0;
                            layer_error <= 1'b1;
                            state       <= ST_IDLE;
                        end else begin
                            current_layer <= int'(start_layer_idx);
                            if (resume_after_pool) begin
                                src_bank <= pooled_bank;
                                dst_bank <= ~pooled_bank;
                            end else begin
                                // Initial preloaded input resides in Bank A.
                                src_bank <= 1'b0;
                                dst_bank <= 1'b1;
                            end
                            busy  <= 1'b1;
                            state <= ST_LAUNCH;
                        end
                    end
                end

                ST_LAUNCH: begin
                    conv_start <= 1'b1;
                    state      <= ST_WAIT;
                end

                ST_WAIT: begin
                    if (conv_error) begin
                        boundary_wait <= 1'b0;
                        busy          <= 1'b0;
                        layer_error   <= 1'b1;
                        state         <= ST_IDLE;
                    end else if (conv_done) begin
                        if (current_needs_pool) begin
                            // Controller owns pooling and completion/handoff after pool_done.
                            boundary_wait <= 1'b1;
                            busy          <= 1'b0;
                            state         <= ST_IDLE;
                        end else if (!next_layer_exists) begin
                            boundary_wait <= 1'b0;
                            sequence_done <= 1'b1;
                            busy          <= 1'b0;
                            state         <= ST_IDLE;
                        end else if (next_layer_compatible) begin
                            boundary_wait <= 1'b0;
                            src_bank      <= dst_bank;
                            dst_bank      <= ~dst_bank;
                            current_layer <= current_layer + 1;
                            state         <= ST_LAUNCH;
                        end else if (!next_layer_is_conv) begin
                            // Direct unpooled handoff to non-conv layer (classifier)
                            boundary_wait    <= 1'b0;
                            classifier_ready <= 1'b1;
                            sequence_done    <= 1'b1;
                            busy             <= 1'b0;
                            state            <= ST_IDLE;
                        end else begin
                            // Geometry mismatch on unpooled conv-to-conv edge
                            boundary_wait <= 1'b1;
                            busy          <= 1'b0;
                            state         <= ST_IDLE;
                        end
                    end
                end

                ST_ERROR: begin
                    busy             <= 1'b0;
                    boundary_wait    <= 1'b0;
                    classifier_ready <= 1'b0;
                    layer_error      <= 1'b1;
                    sequence_done    <= 1'b0;
                    state            <= ST_IDLE;
                end

                default: begin
                    boundary_wait <= 1'b0;
                    busy          <= 1'b0;
                    state         <= ST_ERROR;
                end
            endcase
        end
    end

endmodule
