`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_pooling
    import dxl_tinycnn_config_pkg::*;
#(
    parameter int unsigned DATA_BITS = `CNN_ACT_BITS,
    parameter int unsigned ADDR_BITS = 16
) (
    input  logic                        clk,
    input  logic                        rst,

    // Control interface
    input  logic                        start,
    input  int unsigned                 in_h,
    input  int unsigned                 in_w,
    input  int unsigned                 channels,
    input  int unsigned                 pool_type,    // 0: bypass, 1: MaxPool
    input  int unsigned                 pool_h,
    input  int unsigned                 pool_w,
    input  int unsigned                 pool_stride,
    input  int unsigned                 out_h_override = 0, // Optional exact dim from config
    input  int unsigned                 out_w_override = 0,

    output logic                        busy,
    output logic                        done,
    output logic                        error,

    // Source feature-buffer read port (1-cycle synchronous latency)
    output logic                        rd_en,
    output logic [ADDR_BITS-1:0]        rd_addr,
    input  logic signed [DATA_BITS-1:0] rd_data,
    input  logic                        rd_valid,
    input  logic                        rd_error,

    // Destination feature-buffer write port
    output logic                        wr_en,
    output logic [ADDR_BITS-1:0]        wr_addr,
    output logic signed [DATA_BITS-1:0] wr_data,
    input  logic                        wr_ready,
    input  logic                        wr_error
);

    localparam int unsigned POOL_NONE    = 0;
    localparam int unsigned POOL_MAXPOOL = 1;

    // Minimum representable signed value for DATA_BITS
    localparam logic signed [DATA_BITS-1:0] NEG_INF =
        $signed({1'b1, {(DATA_BITS-1){1'b0}}});

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_CHECK_CFG,
        ST_RD_REQ,
        ST_RD_WAIT,
        ST_WR_WAIT,
        ST_ADVANCE,
        ST_DONE,
        ST_ERROR
    } state_t;

    state_t state;

    int unsigned in_h_reg, in_w_reg, out_h_reg, out_w_reg, ch_cnt_reg;
    int unsigned pool_h_reg, pool_w_reg, stride_reg;

    int unsigned out_y, out_x, ch_idx;
    int unsigned win_y, win_x;
    int unsigned src_y, src_x;
    int unsigned src_addr_comb, dst_addr_comb;
    logic        win_in_bounds;
    logic        has_sample;

    logic signed [DATA_BITS-1:0] max_val;
    logic                        rd_req_sent;

    always_comb begin
        src_y         = (out_y * stride_reg) + win_y;
        src_x         = (out_x * stride_reg) + win_x;
        win_in_bounds = (src_y < in_h_reg) && (src_x < in_w_reg);
        src_addr_comb = ((src_y * in_w_reg) + src_x) * ch_cnt_reg + ch_idx;
        dst_addr_comb = ((out_y * out_w_reg) + out_x) * ch_cnt_reg + ch_idx;

        rd_en   = (state == ST_RD_REQ) && win_in_bounds && !rd_req_sent;
        rd_addr = ADDR_BITS'(src_addr_comb);

        wr_en   = (state == ST_WR_WAIT);
        wr_addr = ADDR_BITS'(dst_addr_comb);
        wr_data = has_sample ? max_val : '0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state        <= ST_IDLE;
            in_h_reg     <= 0;
            in_w_reg     <= 0;
            out_h_reg    <= 0;
            out_w_reg    <= 0;
            ch_cnt_reg   <= 0;
            pool_h_reg   <= 0;
            pool_w_reg   <= 0;
            stride_reg   <= 0;
            out_y        <= 0;
            out_x        <= 0;
            ch_idx       <= 0;
            win_y        <= 0;
            win_x        <= 0;
            max_val      <= NEG_INF;
            has_sample   <= 1'b0;
            rd_req_sent  <= 1'b0;
            busy         <= 1'b0;
            done         <= 1'b0;
            error        <= 1'b0;
        end else begin
            done  <= 1'b0;
            error <= 1'b0;

            unique case (state)
                ST_IDLE: begin
                    busy        <= 1'b0;
                    rd_req_sent <= 1'b0;

                    if (start) begin
                        busy  <= 1'b1;
                        state <= ST_CHECK_CFG;
                    end
                end

                ST_CHECK_CFG: begin
                    if ((in_h == 0) || (in_w == 0) || (channels == 0)) begin
                        state <= ST_ERROR;
                    end else if (pool_type == POOL_NONE) begin
                        // Dimensions are validated above before bypassing pooling
                        state <= ST_DONE;
                    end else if (pool_type == POOL_MAXPOOL) begin
                        if ((pool_h == 0) || (pool_w == 0) || (pool_stride == 0)) begin
                            state <= ST_ERROR;
                        end else begin
                            in_h_reg    <= in_h;
                            in_w_reg    <= in_w;
                            pool_h_reg  <= pool_h;
                            pool_w_reg  <= pool_w;
                            stride_reg  <= pool_stride;
                            ch_cnt_reg  <= channels;
                            out_h_reg   <= (out_h_override != 0) ? out_h_override :
                                           ((in_h + pool_stride - 1) / pool_stride);
                            out_w_reg   <= (out_w_override != 0) ? out_w_override :
                                           ((in_w + pool_stride - 1) / pool_stride);
                            out_y       <= 0;
                            out_x       <= 0;
                            ch_idx      <= 0;
                            win_y       <= 0;
                            win_x       <= 0;
                            max_val     <= NEG_INF;
                            has_sample  <= 1'b0;
                            rd_req_sent <= 1'b0;
                            state       <= ST_RD_REQ;
                        end
                    end else begin
                        state <= ST_ERROR;
                    end
                end

                ST_RD_REQ: begin
                    if (rd_error || wr_error) begin
                        rd_req_sent <= 1'b0;
                        state       <= ST_ERROR;
                    end else if (!win_in_bounds) begin
                        if (win_x + 1 < pool_w_reg) begin
                            win_x <= win_x + 1;
                        end else begin
                            win_x <= 0;
                            if (win_y + 1 < pool_h_reg) begin
                                win_y <= win_y + 1;
                            end else begin
                                state <= ST_WR_WAIT;
                            end
                        end
                    end else begin
                        rd_req_sent <= 1'b1;
                        state       <= ST_RD_WAIT;
                    end
                end

                ST_RD_WAIT: begin
                    if (rd_error) begin
                        rd_req_sent <= 1'b0;
                        state       <= ST_ERROR;
                    end else if (rd_valid) begin
                        rd_req_sent <= 1'b0;
                        if (!has_sample || (rd_data > max_val)) begin
                            max_val    <= rd_data;
                            has_sample <= 1'b1;
                        end

                        if (win_x + 1 < pool_w_reg) begin
                            win_x <= win_x + 1;
                            state <= ST_RD_REQ;
                        end else begin
                            win_x <= 0;
                            if (win_y + 1 < pool_h_reg) begin
                                win_y <= win_y + 1;
                                state <= ST_RD_REQ;
                            end else begin
                                state <= ST_WR_WAIT;
                            end
                        end
                    end
                end

                ST_WR_WAIT: begin
                    if (wr_error) begin
                        state <= ST_ERROR;
                    end else if (wr_ready) begin
                        state <= ST_ADVANCE;
                    end
                end

                ST_ADVANCE: begin
                    win_y      <= 0;
                    win_x      <= 0;
                    max_val    <= NEG_INF;
                    has_sample <= 1'b0;

                    if (ch_idx + 1 < ch_cnt_reg) begin
                        ch_idx <= ch_idx + 1;
                        state  <= ST_RD_REQ;
                    end else begin
                        ch_idx <= 0;
                        if (out_x + 1 < out_w_reg) begin
                            out_x <= out_x + 1;
                            state <= ST_RD_REQ;
                        end else begin
                            out_x <= 0;
                            if (out_y + 1 < out_h_reg) begin
                                out_y <= out_y + 1;
                                state <= ST_RD_REQ;
                            end else begin
                                state <= ST_DONE;
                            end
                        end
                    end
                end

                ST_DONE: begin
                    busy  <= 1'b0;
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                ST_ERROR: begin
                    busy        <= 1'b0;
                    done        <= 1'b0;
                    error       <= 1'b1;
                    rd_req_sent <= 1'b0;
                    state       <= ST_IDLE;
                end

                default: begin
                    state <= ST_ERROR;
                end
            endcase
        end
    end

endmodule
