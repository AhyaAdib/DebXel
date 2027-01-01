`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_conv_engine
    import dxl_tinycnn_config_pkg::*;
#(
    parameter int unsigned ACT_BITS          = `CNN_ACT_BITS,
    parameter int unsigned WEIGHT_BITS       = `CNN_WEIGHT_BITS,
    parameter int unsigned ACC_BITS          = `CNN_ACC_BITS,
    parameter int unsigned LAYER_IDX_BITS    = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1,
    parameter int unsigned PARAM_ADDR_BITS   = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1,
    parameter int unsigned FEATURE_ADDR_BITS = 16
) (
    input  logic                         clk,
    input  logic                         rst,

    // Layer control
    input  logic                         start,
    input  logic [LAYER_IDX_BITS-1:0]    layer_idx,
    output logic                         busy,
    output logic                         layer_done,
    output logic                         layer_error,
    output logic                         layer_overflow,

    // Input feature-map memory
    output logic                         feature_rd_en,
    output logic [FEATURE_ADDR_BITS-1:0] feature_rd_addr,
    input  logic signed [ACT_BITS-1:0]   feature_rd_data,
    input  logic                         feature_rd_valid,
    input  logic                         feature_rd_error,

    // Output feature-map memory
    output logic                         feature_wr_en,
    input  logic                         feature_wr_ready,
    output logic [FEATURE_ADDR_BITS-1:0] feature_wr_addr,
    output logic signed [ACT_BITS-1:0]   feature_wr_data,
    input  logic                         feature_wr_error,

    // Parameter manager interface
    output logic [LAYER_IDX_BITS-1:0]    param_layer_idx,
    output logic                         param_is_bias,
    output logic [PARAM_ADDR_BITS-1:0]   param_local_addr,
    output logic                         param_rd_en,
    input  logic signed [ACC_BITS-1:0]   param_data,
    input  logic                         param_valid,
    input  logic                         param_error
);

    localparam int unsigned CONV2D_TYPE = 1;
    localparam int unsigned EFFECTIVE_LAYER_COUNT =
        (CNN_LAYER_COUNT > 0) ? CNN_LAYER_COUNT : `CNN_NUM_LAYERS;

    typedef enum logic [3:0] {
        ST_IDLE,
        ST_LOAD_CONFIG,
        ST_BIAS_REQUEST,
        ST_BIAS_WAIT,
        ST_TAP_REQUEST,
        ST_TAP_WAIT,
        ST_MAC_FEED,
        ST_MAC_WAIT,
        ST_OUTPUT_WRITE,
        ST_ADVANCE,
        ST_DONE,
        ST_ERROR
    } state_t;

    state_t state;

    // Layer configuration registers & FSM temporaries
    cnn_layer_cfg_t            active_cfg;
    cnn_layer_cfg_t            cfg_cand;
    cnn_layer_cfg_t            cfg_now;
    logic [LAYER_IDX_BITS-1:0] active_layer;
    int unsigned               in_h, in_w, in_ch;
    int unsigned               conv_out_h, conv_out_w, out_ch;
    int unsigned               kernel_h, kernel_w, stride, padding;
    int unsigned               activation_type;
    int unsigned               total_taps;
    logic                      use_bias;

    // Loop & address counters
    int unsigned               output_y, output_x, output_ch;
    int unsigned               kernel_y, kernel_x, input_ch;
    int unsigned               tap_count;
    int unsigned               in_y_raw, in_x_raw;
    int unsigned               current_input_y, current_input_x;
    int unsigned               weight_local_address;
    int unsigned               input_feature_address;
    int unsigned               output_feature_address;
    logic                      tap_in_bounds;

    // Capture flags for split memory/parameter completion
    logic                      weight_captured;
    logic                      feat_captured;
    logic                      param_req_sent;
    logic                      feat_req_sent;
    logic                      next_weight_cap;
    logic                      next_feat_cap;
    logic                      tap_x_err;

    // Datapath & MAC signals
    logic signed [ACT_BITS-1:0]    activation_reg;
    logic signed [WEIGHT_BITS-1:0] weight_reg;
    logic signed [ACC_BITS-1:0]    bias_reg;
    logic signed [ACT_BITS-1:0]    mac_result;
    logic signed [ACC_BITS-1:0]    mac_accumulator;
    logic                          mac_overflow;
    logic                          mac_valid;
    logic                          mac_ready;
    logic                          mac_input_valid;
    logic                          mac_input_ready;
    logic                          mac_first;
    logic                          mac_last;

    // Coordinate & memory address calculation (OHWI weights, HWC features)
    always_comb begin
        in_y_raw        = (output_y * stride) + kernel_y;
        in_x_raw        = (output_x * stride) + kernel_x;
        current_input_y = 0;
        current_input_x = 0;
        tap_in_bounds   = 1'b0;

        if ((in_y_raw >= padding) && (in_x_raw >= padding)) begin
            current_input_y = in_y_raw - padding;
            current_input_x = in_x_raw - padding;
            tap_in_bounds   = (current_input_y < in_h) && (current_input_x < in_w);
        end

        weight_local_address   = (((output_ch * kernel_h + kernel_y) * kernel_w + kernel_x) * in_ch) + input_ch;
        input_feature_address  = ((current_input_y * in_w) + current_input_x) * in_ch + input_ch;
        output_feature_address = ((output_y * conv_out_w) + output_x) * out_ch + output_ch;
    end

    // MAC control & instantiation
    assign mac_first = (tap_count == 0);
    assign mac_last  = (total_taps > 0) && (tap_count == (total_taps - 1));
    assign mac_ready = (state == ST_MAC_WAIT);

    cnn_mac #(
        .ACT_BITS    (ACT_BITS),
        .WEIGHT_BITS (WEIGHT_BITS),
        .ACC_BITS    (ACC_BITS),
        .FRAC_BITS   (`CNN_FRAC_BITS)
    ) u_cnn_mac (
        .clk             (clk),
        .rst             (rst),
        .in_valid        (mac_input_valid),
        .in_ready        (mac_input_ready),
        .activation_in   (activation_reg),
        .weight_in       (weight_reg),
        .in_first        (mac_first),
        .in_last         (mac_last),
        .bias_enable     (use_bias),
        .bias_in         (bias_reg),
        .out_valid       (mac_valid),
        .out_ready       (mac_ready),
        .out_accumulator (mac_accumulator),
        .out_result      (mac_result),
        .out_overflow    (mac_overflow)
    );

    // Parameter manager request mux
    always_comb begin
        param_layer_idx  = active_layer;
        param_is_bias    = 1'b0;
        param_local_addr = '0;
        param_rd_en      = 1'b0;

        unique case (state)
            ST_BIAS_REQUEST: begin
                param_is_bias    = 1'b1;
                param_local_addr = PARAM_ADDR_BITS'(output_ch);
                param_rd_en      = use_bias && !param_req_sent;
            end
            ST_TAP_REQUEST: begin
                param_is_bias    = 1'b0;
                param_local_addr = PARAM_ADDR_BITS'(weight_local_address);
                param_rd_en      = !param_req_sent;
            end
            default: begin
                param_rd_en      = 1'b0;
            end
        endcase
    end

    // Feature-map read/write (raw MAC output; activation owned by cnn_activation)
    always_comb begin
        feature_rd_en   = 1'b0;
        feature_rd_addr = '0;
        feature_wr_en   = 1'b0;
        feature_wr_addr = '0;
        feature_wr_data = '0;

        if ((state == ST_TAP_REQUEST) && tap_in_bounds && !feat_req_sent) begin
            feature_rd_en   = 1'b1;
            feature_rd_addr = FEATURE_ADDR_BITS'(input_feature_address);
        end

        if (state == ST_OUTPUT_WRITE) begin
            feature_wr_en   = 1'b1;
            feature_wr_addr = FEATURE_ADDR_BITS'(output_feature_address);
            feature_wr_data = mac_result;
        end
    end

    // Main controller FSM
    always_ff @(posedge clk) begin
        if (rst) begin
            state           <= ST_IDLE;
            active_cfg      <= '0;
            cfg_cand        <= '0;
            cfg_now         <= '0;
            active_layer    <= '0;
            in_h            <= 0;
            in_w            <= 0;
            in_ch           <= 0;
            conv_out_h      <= 0;
            conv_out_w      <= 0;
            out_ch          <= 0;
            kernel_h        <= 0;
            kernel_w        <= 0;
            stride          <= 0;
            padding         <= 0;
            activation_type <= 0;
            total_taps      <= 0;
            use_bias        <= 1'b0;
            output_y        <= 0;
            output_x        <= 0;
            output_ch       <= 0;
            kernel_y        <= 0;
            kernel_x        <= 0;
            input_ch        <= 0;
            tap_count       <= 0;
            weight_captured <= 1'b0;
            feat_captured   <= 1'b0;
            param_req_sent  <= 1'b0;
            feat_req_sent   <= 1'b0;
            next_weight_cap <= 1'b0;
            next_feat_cap   <= 1'b0;
            tap_x_err       <= 1'b0;
            activation_reg  <= '0;
            weight_reg      <= '0;
            bias_reg        <= '0;
            mac_input_valid <= 1'b0;
            busy            <= 1'b0;
            layer_done      <= 1'b0;
            layer_error     <= 1'b0;
            layer_overflow  <= 1'b0;
        end else begin
            layer_done  <= 1'b0;
            layer_error <= 1'b0;

            unique case (state)
                ST_IDLE: begin
                    busy            <= 1'b0;
                    mac_input_valid <= 1'b0;
                    param_req_sent  <= 1'b0;
                    feat_req_sent   <= 1'b0;

                    if (start) begin
                        cfg_cand       = get_layer_cfg(int'(layer_idx));
                        layer_overflow <= 1'b0;

                        if ((int'(layer_idx) >= int'(EFFECTIVE_LAYER_COUNT)) ||
                            (cfg_cand.layer_type !== CONV2D_TYPE)) begin
                            $display("[ERR] ST_IDLE reject: idx=%0d eff_cnt=%0d type=%0d exp=%0d",
                                     layer_idx, EFFECTIVE_LAYER_COUNT,
                                     cfg_cand.layer_type, CONV2D_TYPE);
                            state <= ST_ERROR;
                        end else begin
                            active_layer <= layer_idx;
                            active_cfg   <= cfg_cand;
                            busy         <= 1'b1;
                            state        <= ST_LOAD_CONFIG;
                        end
                    end
                end

                ST_LOAD_CONFIG: begin
                    cfg_now = get_layer_cfg(int'(active_layer));

                    active_cfg      <= cfg_now;
                    in_h            <= cfg_now.in_h;
                    in_w            <= cfg_now.in_w;
                    in_ch           <= cfg_now.in_ch;
                    conv_out_h      <= cfg_now.conv_h;
                    conv_out_w      <= cfg_now.conv_w;
                    out_ch          <= cfg_now.out_ch;
                    kernel_h        <= cfg_now.kernel_h;
                    kernel_w        <= cfg_now.kernel_w;
                    stride          <= cfg_now.stride;
                    padding         <= cfg_now.padding;
                    activation_type <= cfg_now.activation;
                    total_taps      <= cfg_now.kernel_h * cfg_now.kernel_w * cfg_now.in_ch;
                    use_bias        <= cfg_now.use_bias[0];

                    output_y        <= 0;
                    output_x        <= 0;
                    output_ch       <= 0;
                    kernel_y        <= 0;
                    kernel_x        <= 0;
                    input_ch        <= 0;
                    tap_count       <= 0;
                    weight_captured <= 1'b0;
                    feat_captured   <= 1'b0;
                    param_req_sent  <= 1'b0;
                    feat_req_sent   <= 1'b0;
                    layer_overflow  <= 1'b0;
                    state           <= ST_BIAS_REQUEST;
                end

                ST_BIAS_REQUEST: begin
                    if (!use_bias) begin
                        bias_reg       <= '0;
                        param_req_sent <= 1'b0;
                        state          <= ST_TAP_REQUEST;
                    end else begin
                        param_req_sent <= 1'b1;
                        state          <= ST_BIAS_WAIT;
                    end
                end

                ST_BIAS_WAIT: begin
                    if (param_error) begin
                        param_req_sent <= 1'b0;
                        state          <= ST_ERROR;
                    end else if (param_valid) begin
                        if (^param_data === 1'bx) begin
                            $error("[CONV_X] BIAS layer=%0d out_ch=%0d param_data=x",
                                   active_layer, output_ch);
                            param_req_sent <= 1'b0;
                            state          <= ST_ERROR;
                        end else begin
                            bias_reg       <= param_data;
                            param_req_sent <= 1'b0;
                            state          <= ST_TAP_REQUEST;
                        end
                    end
                end

                ST_TAP_REQUEST: begin
                    weight_captured <= 1'b0;
                    feat_captured   <= !tap_in_bounds;
                    activation_reg  <= '0;
                    param_req_sent  <= 1'b1;
                    feat_req_sent   <= tap_in_bounds;
                    state           <= ST_TAP_WAIT;
                end

                ST_TAP_WAIT: begin
                    if (param_error || feature_rd_error) begin
                        weight_captured <= 1'b0;
                        feat_captured   <= 1'b0;
                        param_req_sent  <= 1'b0;
                        feat_req_sent   <= 1'b0;
                        mac_input_valid <= 1'b0;
                        state           <= ST_ERROR;
                    end else begin
                        next_weight_cap = weight_captured;
                        next_feat_cap   = feat_captured;
                        tap_x_err       = 1'b0;

                        if (param_valid && !weight_captured) begin
                            if (^param_data === 1'bx) begin
                                $error("[CONV_X] WEIGHT layer=%0d out=(%0d,%0d,%0d) tap=%0d addr=%0d param_data=x",
                                       active_layer, output_y, output_x, output_ch,
                                       tap_count, weight_local_address);
                                tap_x_err = 1'b1;
                            end else begin
                                weight_reg      <= WEIGHT_BITS'($signed(param_data));
                                next_weight_cap  = 1'b1;
                                param_req_sent  <= 1'b0;
                            end
                        end

                        if (tap_in_bounds && feature_rd_valid && !feat_captured) begin
                            if (^feature_rd_data === 1'bx) begin
                                $error("[CONV_X] FEAT layer=%0d out=(%0d,%0d,%0d) tap=%0d addr=%0d feat_data=x",
                                       active_layer, output_y, output_x, output_ch,
                                       tap_count, input_feature_address);
                                tap_x_err = 1'b1;
                            end else begin
                                activation_reg  <= feature_rd_data;
                                next_feat_cap    = 1'b1;
                                feat_req_sent   <= 1'b0;
                            end
                        end

                        if (tap_x_err) begin
                            weight_captured <= 1'b0;
                            feat_captured   <= 1'b0;
                            param_req_sent  <= 1'b0;
                            feat_req_sent   <= 1'b0;
                            mac_input_valid <= 1'b0;
                            state           <= ST_ERROR;
                        end else begin
                            weight_captured <= next_weight_cap;
                            feat_captured   <= next_feat_cap;

                            if (next_weight_cap && next_feat_cap) begin
                                mac_input_valid <= 1'b1;
                                state           <= ST_MAC_FEED;
                            end
                        end
                    end
                end

                ST_MAC_FEED: begin
                    if (mac_input_valid && mac_input_ready) begin
                        mac_input_valid <= 1'b0;

                        if (mac_last) begin
                            state <= ST_MAC_WAIT;
                        end else begin
                            if (input_ch + 1 < in_ch) begin
                                input_ch <= input_ch + 1;
                            end else begin
                                input_ch <= 0;
                                if (kernel_x + 1 < kernel_w) begin
                                    kernel_x <= kernel_x + 1;
                                end else begin
                                    kernel_x <= 0;
                                    if (kernel_y + 1 < kernel_h) begin
                                        kernel_y <= kernel_y + 1;
                                    end
                                end
                            end
                            tap_count <= tap_count + 1;
                            state     <= ST_TAP_REQUEST;
                        end
                    end
                end

                ST_MAC_WAIT: begin
                    if (mac_valid) begin
                        if (mac_overflow) begin
                            layer_overflow <= 1'b1;
                        end
                        state <= ST_OUTPUT_WRITE;
                    end
                end

                ST_OUTPUT_WRITE: begin
                    if (feature_wr_error) begin
                        state <= ST_ERROR;
                    end else if (feature_wr_ready) begin
                        state <= ST_ADVANCE;
                    end
                end

                ST_ADVANCE: begin
                    kernel_y  <= 0;
                    kernel_x  <= 0;
                    input_ch  <= 0;
                    tap_count <= 0;

                    if (output_ch + 1 < out_ch) begin
                        output_ch <= output_ch + 1;
                        state     <= ST_BIAS_REQUEST;
                    end else begin
                        output_ch <= 0;
                        if (output_x + 1 < conv_out_w) begin
                            output_x <= output_x + 1;
                            state    <= ST_BIAS_REQUEST;
                        end else begin
                            output_x <= 0;
                            if (output_y + 1 < conv_out_h) begin
                                output_y <= output_y + 1;
                                state    <= ST_BIAS_REQUEST;
                            end else begin
                                state <= ST_DONE;
                            end
                        end
                    end
                end

                ST_DONE: begin
                    busy       <= 1'b0;
                    layer_done <= 1'b1;
                    state      <= ST_IDLE;
                end

                ST_ERROR: begin
                    busy            <= 1'b0;
                    layer_error     <= 1'b1;
                    layer_overflow  <= 1'b0;
                    mac_input_valid <= 1'b0;
                    weight_captured <= 1'b0;
                    feat_captured   <= 1'b0;
                    param_req_sent  <= 1'b0;
                    feat_req_sent   <= 1'b0;
                    state           <= ST_IDLE;
                end

                default: begin
                    state <= ST_ERROR;
                end
            endcase
        end
    end

endmodule
