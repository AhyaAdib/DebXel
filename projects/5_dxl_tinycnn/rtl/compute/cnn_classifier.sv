`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_classifier
    import dxl_tinycnn_config_pkg::*;
#(
    parameter int unsigned ACT_BITS         = `CNN_ACT_BITS,
    parameter int unsigned WEIGHT_BITS      = `CNN_WEIGHT_BITS,
    parameter int unsigned ACC_BITS         = `CNN_ACC_BITS,
    parameter int unsigned FRAC_BITS        = `CNN_FRAC_BITS,
    parameter int unsigned LAYER_IDX_BITS   = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1,
    parameter int unsigned ADDR_BITS        = 16,
    parameter int unsigned PARAM_ADDR_BITS  = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1,
    parameter int unsigned NUM_CLASSES      = `CNN_NUM_CLASSES,
    parameter int unsigned NUM_FEATURES     = 1024,
    parameter int unsigned CLASSIFIER_LAYER = 6
) (
    input  logic                              clk,
    input  logic                              rst,

    input  logic                              start,
    output logic                              busy,
    output logic                              done,
    output logic                              error,
    output logic                              overflow,

    output logic                              feature_rd_en,
    output logic [ADDR_BITS-1:0]              feature_rd_addr,
    input  logic signed [ACT_BITS-1:0]        feature_rd_data,
    input  logic                              feature_rd_valid,
    input  logic                              feature_rd_error,

    output logic [LAYER_IDX_BITS-1:0]         param_layer_idx,
    output logic                              param_is_bias,
    output logic [PARAM_ADDR_BITS-1:0]        param_local_addr,
    output logic                              param_rd_en,
    input  logic signed [ACC_BITS-1:0]        param_data,
    input  logic                              param_valid,
    input  logic                              param_error,

    output logic signed [ACC_BITS-1:0]        class_scores [0:NUM_CLASSES-1],
    output logic                              scores_valid
);

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_CHECK_CFG,
        ST_BIAS_REQ,
        ST_BIAS_WAIT,
        ST_TAP_REQ,
        ST_TAP_WAIT,
        ST_MAC_SUBMIT,
        ST_MAC_WAIT,
        ST_CLASS_STORE,
        ST_DONE,
        ST_ERROR
    } state_t;

    state_t state;

    int unsigned class_idx;
    int unsigned feat_idx;

    logic                        feat_req_sent;
    logic                        weight_req_sent;
    logic                        feat_captured;
    logic                        weight_captured;
    logic signed [ACT_BITS-1:0]    feat_data_reg;
    logic signed [WEIGHT_BITS-1:0] weight_data_reg;
    logic signed [ACC_BITS-1:0]    bias_reg;

    logic signed [ACC_BITS-1:0]    acc_reg;
    logic signed [ACC_BITS-1:0]    scores_reg [0:NUM_CLASSES-1];
    logic                        overflow_reg;

    logic                        mac_in_valid;
    logic                        mac_in_ready;
    logic signed [ACT_BITS-1:0]    mac_activation_in;
    logic signed [WEIGHT_BITS-1:0] mac_weight_in;
    logic                        mac_in_first;
    logic                        mac_in_last;
    logic                        mac_bias_enable;
    logic signed [ACC_BITS-1:0]    mac_bias_in;
    logic                        mac_out_valid;
    logic                        mac_out_ready;
    logic signed [ACC_BITS-1:0]    mac_out_accumulator;
    logic signed [ACT_BITS-1:0]    mac_out_result;
    logic                        mac_out_overflow;

    wire logic bias_has_x = (^bias_reg === 1'bx);
    wire logic feat_has_x = (^feat_data_reg === 1'bx);
    wire logic wt_has_x   = (^weight_data_reg === 1'bx);
    wire logic acc_has_x  = (^mac_out_accumulator === 1'bx);

    always_comb begin
        feature_rd_en    = 1'b0;
        feature_rd_addr  = ADDR_BITS'(feat_idx);
        param_layer_idx  = LAYER_IDX_BITS'(CLASSIFIER_LAYER);
        param_is_bias    = 1'b0;
        param_local_addr = '0;
        param_rd_en      = 1'b0;

        if (state == ST_BIAS_REQ) begin
            param_is_bias    = 1'b1;
            param_local_addr = PARAM_ADDR_BITS'(class_idx);
            param_rd_en      = 1'b1;
        end else if (state == ST_TAP_REQ) begin
            if (!feat_captured && !feat_req_sent) begin
                feature_rd_en   = 1'b1;
                feature_rd_addr = ADDR_BITS'(feat_idx);
            end
            if (!weight_captured && !weight_req_sent) begin
                param_is_bias    = 1'b0;
                param_local_addr = PARAM_ADDR_BITS'(class_idx * NUM_FEATURES + feat_idx);
                param_rd_en      = 1'b1;
            end
        end
    end

    cnn_mac #(
        .ACT_BITS    (ACT_BITS),
        .WEIGHT_BITS (WEIGHT_BITS),
        .ACC_BITS    (ACC_BITS),
        .FRAC_BITS   (FRAC_BITS)
    ) u_classifier_mac (
        .clk             (clk),
        .rst             (rst),
        .in_valid        (mac_in_valid),
        .in_ready        (mac_in_ready),
        .activation_in   (mac_activation_in),
        .weight_in       (mac_weight_in),
        .in_first        (mac_in_first),
        .in_last         (mac_in_last),
        .bias_enable     (mac_bias_enable),
        .bias_in         (mac_bias_in),
        .out_valid       (mac_out_valid),
        .out_ready       (mac_out_ready),
        .out_accumulator (mac_out_accumulator),
        .out_result      (mac_out_result),
        .out_overflow    (mac_out_overflow)
    );

    always_comb begin
        mac_in_valid      = (state == ST_MAC_SUBMIT);
        mac_activation_in = feat_data_reg;
        mac_weight_in     = weight_data_reg;
        mac_in_first      = (feat_idx == 0);
        mac_in_last       = (feat_idx == (NUM_FEATURES - 1));
        mac_bias_enable   = mac_in_last;
        mac_bias_in       = bias_reg;
        mac_out_ready     = (state == ST_MAC_WAIT);
    end

    always_comb begin
        for (int i = 0; i < int'(NUM_CLASSES); i++) begin
            class_scores[i] = scores_reg[i];
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state           <= ST_IDLE;
            class_idx       <= 0;
            feat_idx        <= 0;
            feat_req_sent   <= 1'b0;
            weight_req_sent <= 1'b0;
            feat_captured   <= 1'b0;
            weight_captured <= 1'b0;
            feat_data_reg   <= '0;
            weight_data_reg <= '0;
            bias_reg        <= '0;
            acc_reg         <= '0;
            overflow_reg    <= 1'b0;
            busy            <= 1'b0;
            done            <= 1'b0;
            error           <= 1'b0;
            overflow        <= 1'b0;
            scores_valid    <= 1'b0;
            for (int i = 0; i < int'(NUM_CLASSES); i++) begin
                scores_reg[i] <= '0;
            end
        end else begin
            done  <= 1'b0;
            error <= 1'b0;

            unique case (state)
                ST_IDLE: begin
                    busy            <= 1'b0;
                    feat_req_sent   <= 1'b0;
                    weight_req_sent <= 1'b0;
                    feat_captured   <= 1'b0;
                    weight_captured <= 1'b0;

                    if (start) begin
                        busy         <= 1'b1;
                        scores_valid <= 1'b0;
                        overflow_reg <= 1'b0;
                        overflow     <= 1'b0;
                        state        <= ST_CHECK_CFG;
                    end
                end

                ST_CHECK_CFG: begin
                    if ((NUM_CLASSES == 0) || (NUM_FEATURES == 0) ||
                        (int'(CLASSIFIER_LAYER) >= int'(CNN_LAYER_COUNT))) begin
                        state <= ST_ERROR;
                    end else begin
                        class_idx <= 0;
                        state     <= ST_BIAS_REQ;
                    end
                end

                ST_BIAS_REQ: begin
                    if (param_error || feature_rd_error) begin
                        state <= ST_ERROR;
                    end else if (param_rd_en) begin
                        state <= ST_BIAS_WAIT;
                    end
                end

                ST_BIAS_WAIT: begin
                    if (param_error || feature_rd_error) begin
                        state <= ST_ERROR;
                    end else if (param_valid) begin
                        if (^param_data === 1'bx) begin
                            $error("[CLS_X] BIAS_WAIT cls=%0d param_data=x", class_idx);
                            state <= ST_ERROR;
                        end else begin
                            bias_reg        <= param_data;
                            feat_idx        <= 0;
                            feat_req_sent   <= 1'b0;
                            weight_req_sent <= 1'b0;
                            feat_captured   <= 1'b0;
                            weight_captured <= 1'b0;
                            acc_reg         <= '0;
                            state           <= ST_TAP_REQ;
                        end
                    end
                end

                ST_TAP_REQ: begin
                    if (feature_rd_error || param_error) begin
                        feat_req_sent   <= 1'b0;
                        weight_req_sent <= 1'b0;
                        state           <= ST_ERROR;
                    end else begin
                        if (feature_rd_en) feat_req_sent   <= 1'b1;
                        if (param_rd_en)   weight_req_sent <= 1'b1;
                        state <= ST_TAP_WAIT;
                    end
                end

                ST_TAP_WAIT: begin
                    if (feature_rd_error || param_error) begin
                        feat_req_sent   <= 1'b0;
                        weight_req_sent <= 1'b0;
                        state           <= ST_ERROR;
                    end else begin
                        logic tap_x;
                        tap_x = 1'b0;

                        if (feature_rd_valid && !feat_captured) begin
                            if (^feature_rd_data === 1'bx) begin
                                $error("[CLS_X] TAP_WAIT cls=%0d feat=%0d feat_data=x addr=%0d",
                                       class_idx, feat_idx, feature_rd_addr);
                                tap_x = 1'b1;
                            end else begin
                                feat_data_reg <= feature_rd_data;
                                feat_captured <= 1'b1;
                                feat_req_sent <= 1'b0;
                            end
                        end

                        if (param_valid && !weight_captured) begin
                            if (^param_data === 1'bx) begin
                                $error("[CLS_X] TAP_WAIT cls=%0d feat=%0d weight_data=x addr=%0d",
                                       class_idx, feat_idx, param_local_addr);
                                tap_x = 1'b1;
                            end else begin
                                weight_data_reg <= WEIGHT_BITS'(param_data);
                                weight_captured <= 1'b1;
                                weight_req_sent <= 1'b0;
                            end
                        end

                        if (tap_x) begin
                            feat_req_sent   <= 1'b0;
                            weight_req_sent <= 1'b0;
                            state           <= ST_ERROR;
                        end else if ((feat_captured || feature_rd_valid) &&
                                   (weight_captured || param_valid)) begin
                            state <= ST_MAC_SUBMIT;
                        end else if ((!feat_captured && !feat_req_sent) ||
                                   (!weight_captured && !weight_req_sent)) begin
                            state <= ST_TAP_REQ;
                        end
                    end
                end

                ST_MAC_SUBMIT: begin
                    if (feature_rd_error || param_error || feat_has_x || wt_has_x ||
                        (mac_in_last && bias_has_x)) begin
                        $error("[CLS_X] MAC_SUBMIT cls=%0d feat=%0d feat_x=%b wt_x=%b bias_x=%b",
                               class_idx, feat_idx, feat_has_x, wt_has_x, bias_has_x);
                        state <= ST_ERROR;
                    end else if (mac_in_ready) begin
                        feat_captured   <= 1'b0;
                        weight_captured <= 1'b0;
                        if (mac_in_last) begin
                            state <= ST_MAC_WAIT;
                        end else begin
                            feat_idx <= feat_idx + 1;
                            state    <= ST_TAP_REQ;
                        end
                    end
                end

                ST_MAC_WAIT: begin
                    if (feature_rd_error || param_error) begin
                        state <= ST_ERROR;
                    end else if (mac_out_valid) begin
                        if (acc_has_x) begin
                            $error("[CLS_X] MAC_WAIT cls=%0d mac_out_accumulator=x", class_idx);
                            state <= ST_ERROR;
                        end else begin
                            acc_reg <= mac_out_accumulator;
                            if (mac_out_overflow) begin
                                overflow_reg <= 1'b1;
                                overflow     <= 1'b1;
                            end
                            state <= ST_CLASS_STORE;
                        end
                    end
                end

                ST_CLASS_STORE: begin
                    scores_reg[class_idx] <= acc_reg;
                    if (class_idx + 1 < int'(NUM_CLASSES)) begin
                        class_idx <= class_idx + 1;
                        state     <= ST_BIAS_REQ;
                    end else begin
                        state <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    scores_valid <= 1'b1;
                    busy         <= 1'b0;
                    done         <= 1'b1;
                    state        <= ST_IDLE;
                end

                ST_ERROR: begin
                    busy            <= 1'b0;
                    done            <= 1'b0;
                    error           <= 1'b1;
                    feat_req_sent   <= 1'b0;
                    weight_req_sent <= 1'b0;
                    feat_captured   <= 1'b0;
                    weight_captured <= 1'b0;
                    state           <= ST_IDLE;
                end

                default: begin
                    state <= ST_ERROR;
                end
            endcase
        end
    end

endmodule
