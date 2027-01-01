`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_argmax
    import dxl_tinycnn_config_pkg::*;
#(
    parameter int unsigned SCORE_BITS  = `CNN_ACC_BITS,
    parameter int unsigned NUM_CLASSES = `CNN_NUM_CLASSES,
    parameter int unsigned IDX_BITS    = (NUM_CLASSES > 1) ? $clog2(NUM_CLASSES) : 1
) (
    input  logic                              clk,
    input  logic                              rst,

    // Control interface
    input  logic                              start,
    input  logic                              scores_valid,
    input  logic signed [SCORE_BITS-1:0]      scores [0:NUM_CLASSES-1],

    output logic                              busy,
    output logic                              done,
    output logic                              valid,
    output logic                              error,

    output logic [IDX_BITS-1:0]               predicted_class,
    output logic signed [SCORE_BITS-1:0]      max_score
);

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_COMPARE,
        ST_DONE,
        ST_ERROR
    } state_t;

    state_t state;

    int unsigned                 cmp_idx;
    logic [IDX_BITS-1:0]         best_idx_reg;
    logic signed [SCORE_BITS-1:0] best_score_reg;
    logic signed [SCORE_BITS-1:0] scores_latched [0:NUM_CLASSES-1];

    always_ff @(posedge clk) begin
        if (rst) begin
            state           <= ST_IDLE;
            cmp_idx         <= 0;
            best_idx_reg    <= '0;
            best_score_reg  <= '0;
            busy            <= 1'b0;
            done            <= 1'b0;
            valid           <= 1'b0;
            error           <= 1'b0;
            predicted_class <= '0;
            max_score       <= '0;
            for (int i = 0; i < int'(NUM_CLASSES); i++) begin
                scores_latched[i] <= '0;
            end
        end else begin
            done  <= 1'b0;
            error <= 1'b0;

            unique case (state)
                ST_IDLE: begin
                    busy <= 1'b0;

                    if (start) begin
                        if ((NUM_CLASSES == 0) || !scores_valid) begin
                            busy  <= 1'b1;
                            state <= ST_ERROR;
                        end else begin
                            for (int i = 0; i < int'(NUM_CLASSES); i++) begin
                                scores_latched[i] <= scores[i];
                            end
                            best_idx_reg   <= '0;
                            best_score_reg <= scores[0];
                            cmp_idx        <= 1;
                            busy           <= 1'b1;
                            valid          <= 1'b0;
                            state          <= (NUM_CLASSES > 1) ? ST_COMPARE : ST_DONE;
                        end
                    end
                end

                ST_COMPARE: begin
                    if ($signed(scores_latched[cmp_idx]) > $signed(best_score_reg)) begin
                        best_score_reg <= scores_latched[cmp_idx];
                        best_idx_reg   <= IDX_BITS'(cmp_idx);
                    end

                    if (cmp_idx + 1 < int'(NUM_CLASSES)) begin
                        cmp_idx <= cmp_idx + 1;
                    end else begin
                        state <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    predicted_class <= best_idx_reg;
                    max_score       <= best_score_reg;
                    valid           <= 1'b1;
                    done            <= 1'b1;
                    busy            <= 1'b0;
                    state           <= ST_IDLE;
                end

                ST_ERROR: begin
                    error <= 1'b1;
                    valid <= 1'b0;
                    busy  <= 1'b0;
                    state <= ST_IDLE;
                end

                default: begin
                    state <= ST_ERROR;
                end
            endcase
        end
    end

endmodule
