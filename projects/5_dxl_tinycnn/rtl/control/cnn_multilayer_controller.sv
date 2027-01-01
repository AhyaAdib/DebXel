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
    output logic                         classifier_ready,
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

    localparam int unsigned CONV2D_TYPE  = 1;
    localparam int unsigned POOL_MAXPOOL = 1;

    typedef enum logic [1:0] {
        CTRL_IDLE,
        CTRL_CONV_ACTIVE,
        CTRL_POOL_START,
        CTRL_POOL_WAIT
    } ctrl_state_t;

    ctrl_state_t ctrl_state;

    // Scheduler & restart signals
    logic                      scheduler_busy;
    logic                      scheduler_conv_start;
    logic                      scheduler_src_bank;
    logic                      scheduler_dst_bank;
    logic                      scheduler_done;
    logic                      scheduler_boundary_wait;
    logic                      scheduler_classifier_ready;
    logic                      scheduler_error;

    logic                      sched_start_mux;
    logic [LAYER_IDX_BITS-1:0] sched_start_idx_mux;
    logic                      auto_restart_pending;
    logic                      resume_after_pool;
    logic                      pooled_bank_reg;
    logic [LAYER_IDX_BITS-1:0] resume_layer_idx;
    logic                      suppress_mid_done;
    logic                      classifier_handoff_pulse;
    logic                      final_pool_done_pulse;

    // Convolution engine signals
    logic                      conv_busy;
    logic                      conv_done;
    logic                      conv_error;
    logic                      conv_overflow;

    // Activation pipeline signals
    logic                      act_in_ready;
    logic                      act_out_valid;
    logic                      act_out_ready;
    logic signed [ACT_BITS-1:0] act_out_data;
    logic                      act_error;

    // Pooling engine signals
    logic                         pool_start;
    logic                         pool_busy;
    logic                         pool_done;
    logic                         pool_error;
    logic                         pool_rd_en;
    logic [FEATURE_ADDR_BITS-1:0] pool_rd_addr;
    logic signed [ACT_BITS-1:0]   pool_rd_data;
    logic                         pool_rd_valid;
    logic                         pool_wr_en;
    logic [FEATURE_ADDR_BITS-1:0] pool_wr_addr;
    logic signed [ACT_BITS-1:0]   pool_wr_data;
    logic                         pool_wr_ready;

    // Engine read/write wires (avoids self-assignment in mux)
    logic                         engine_rd_en;
    logic [FEATURE_ADDR_BITS-1:0] engine_rd_addr;
    logic                         engine_wr_en;
    logic                         engine_wr_ready;
    logic [FEATURE_ADDR_BITS-1:0] engine_wr_addr;
    logic signed [ACT_BITS-1:0]   engine_wr_data;

    // Feature buffer port wires
    logic                         buf_rd_en;
    logic                         feature_rd_bank;
    logic [FEATURE_ADDR_BITS-1:0] buf_rd_addr;
    logic signed [ACT_BITS-1:0]   feature_rd_data;
    logic                         feature_rd_valid;
    logic                         buffer_rd_error;

    logic                         buffer_wr_en;
    logic                         buffer_wr_ready;
    logic                         buffer_wr_bank;
    logic [FEATURE_ADDR_BITS-1:0] buffer_wr_addr;
    logic signed [ACT_BITS-1:0]   buffer_wr_data;
    logic                         buffer_wr_error;

    // Unified engine/controller error wires
    logic                         engine_feature_rd_error;
    logic                         engine_feature_wr_error;
    logic                         controller_error;

    // Parameter manager signals
    logic [LAYER_IDX_BITS-1:0]    param_layer_idx;
    logic                         param_is_bias;
    logic [PARAM_ADDR_BITS-1:0]   param_local_addr;
    logic                         param_rd_en;

    logic signed [ACC_BITS-1:0]   param_data;
    logic                         param_valid;
    logic                         param_error;

    cnn_layer_cfg_t active_cfg;
    cnn_layer_cfg_t next_cfg;
    logic           active_needs_pool;
    logic           next_layer_exists;
    logic           next_layer_is_conv;

    always_comb begin
        active_cfg         = get_layer_cfg(int'(active_layer_idx));
        next_layer_exists  = (int'(active_layer_idx) + 1) < int'(CNN_LAYER_COUNT);
        next_cfg           = next_layer_exists ? get_layer_cfg(int'(active_layer_idx) + 1) : '0;
        next_layer_is_conv = next_layer_exists && (next_cfg.layer_type == CONV2D_TYPE);
        active_needs_pool  = (active_cfg.pool_type == POOL_MAXPOOL);
    end

    assign engine_feature_rd_error = buffer_rd_error;
    assign engine_feature_wr_error = buffer_wr_error;
    assign mem_error               = buffer_rd_error || buffer_wr_error;
    assign controller_error        = conv_error || mem_error || param_error || act_error || pool_error;

    // External start takes priority over automatic post-pool restart.
    assign sched_start_mux     = start || (auto_restart_pending && (ctrl_state == CTRL_CONV_ACTIVE));
    assign sched_start_idx_mux = start ? start_layer_idx : resume_layer_idx;

    // Layer scheduler
    cnn_layer_scheduler #(
        .LAYER_IDX_BITS(LAYER_IDX_BITS)
    ) u_layer_scheduler (
        .clk               (clk),
        .rst               (rst),
        .start             (sched_start_mux),
        .resume_after_pool (resume_after_pool),
        .pooled_bank       (pooled_bank_reg),
        .start_layer_idx   (sched_start_idx_mux),
        .conv_done         (conv_done),
        .conv_error        (controller_error),
        .conv_start        (scheduler_conv_start),
        .active_layer_idx  (active_layer_idx),
        .src_bank          (scheduler_src_bank),
        .dst_bank          (scheduler_dst_bank),
        .busy              (scheduler_busy),
        .sequence_done     (scheduler_done),
        .boundary_wait     (scheduler_boundary_wait),
        .classifier_ready  (scheduler_classifier_ready),
        .layer_error       (scheduler_error)
    );

    // Keep busy continuously asserted across conv -> pool_start -> pool_wait -> resume/done,
    // but drop immediately on error so rejected starts (e.g. MC09) do not report busy=1.
    assign busy = !scheduler_error && !controller_error && (
                      scheduler_busy ||
                      pool_busy ||
                      pool_start ||
                      auto_restart_pending ||
                      (ctrl_state != CTRL_IDLE)
                  );

    assign boundary_wait = (ctrl_state == CTRL_POOL_START) ||
                           (ctrl_state == CTRL_POOL_WAIT) ||
                           (scheduler_boundary_wait && !active_needs_pool);

    assign classifier_ready = scheduler_classifier_ready || classifier_handoff_pulse;
    assign sequence_done    = (scheduler_done && !suppress_mid_done) ||
                              classifier_handoff_pulse ||
                              final_pool_done_pulse;
    assign layer_error      = scheduler_error || mem_error || act_error || pool_error;

    // Convolution engine (WP05/WP-B3 raw output)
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
        .feature_rd_en    (engine_rd_en),
        .feature_rd_addr  (engine_rd_addr),
        .feature_rd_data  (feature_rd_data),
        .feature_rd_valid (feature_rd_valid),
        .feature_rd_error (engine_feature_rd_error),
        .feature_wr_en    (engine_wr_en),
        .feature_wr_ready (engine_wr_ready),
        .feature_wr_addr  (engine_wr_addr),
        .feature_wr_data  (engine_wr_data),
        .feature_wr_error (engine_feature_wr_error),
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

    // Activation stage (WP-B1)
    assign act_out_ready   = !input_load_en && (ctrl_state != CTRL_POOL_WAIT) && buffer_wr_ready;
    assign engine_wr_ready = act_in_ready && !input_load_en;

    cnn_activation #(
        .DATA_BITS(ACT_BITS)
    ) u_activation (
        .clk             (clk),
        .rst             (rst),
        .in_valid        (engine_wr_en),
        .in_ready        (act_in_ready),
        .in_data         (engine_wr_data),
        .activation_type (active_cfg.activation[1:0]),
        .out_valid       (act_out_valid),
        .out_ready       (act_out_ready),
        .out_data        (act_out_data),
        .error           (act_error)
    );

    // Pooling stage (WP-B2)
    cnn_pooling #(
        .DATA_BITS (ACT_BITS),
        .ADDR_BITS (FEATURE_ADDR_BITS)
    ) u_pooling (
        .clk         (clk),
        .rst         (rst),
        .start       (pool_start),
        .in_h        (active_cfg.conv_h),
        .in_w        (active_cfg.conv_w),
        .channels    (active_cfg.out_ch),
        .pool_type   (active_cfg.pool_type),
        .pool_h      (active_cfg.pool_h),
        .pool_w      (active_cfg.pool_w),
        .pool_stride (active_cfg.pool_stride),
        .busy        (pool_busy),
        .done        (pool_done),
        .error       (pool_error),
        .rd_en       (pool_rd_en),
        .rd_addr     (pool_rd_addr),
        .rd_data     (pool_rd_data),
        .rd_valid    (pool_rd_valid),
        .rd_error    (buffer_rd_error),
        .wr_en       (pool_wr_en),
        .wr_addr     (pool_wr_addr),
        .wr_data     (pool_wr_data),
        .wr_ready    (pool_wr_ready),
        .wr_error    (buffer_wr_error)
    );

    // Read port mux: conv engine during conv, pooling engine during pool
    always_comb begin
        if (ctrl_state == CTRL_POOL_WAIT) begin
            buf_rd_en       = pool_rd_en;
            feature_rd_bank = scheduler_dst_bank;
            buf_rd_addr     = pool_rd_addr;
        end else begin
            buf_rd_en       = engine_rd_en;
            feature_rd_bank = scheduler_src_bank;
            buf_rd_addr     = engine_rd_addr;
        end
    end

    assign pool_rd_data  = (ctrl_state == CTRL_POOL_WAIT) ? feature_rd_data  : '0;
    assign pool_rd_valid = (ctrl_state == CTRL_POOL_WAIT) ? feature_rd_valid : 1'b0;

    // Dual-bank feature buffer write arbitration (loop-free)
    always_comb begin
        buffer_wr_en   = 1'b0;
        buffer_wr_bank = scheduler_dst_bank;
        buffer_wr_addr = engine_wr_addr;
        buffer_wr_data = act_out_data;

        if (input_load_en) begin
            buffer_wr_bank = 1'b0;
            buffer_wr_addr = input_load_addr;
            buffer_wr_data = input_load_data;
            buffer_wr_en   = input_load_ready;
        end else if (ctrl_state == CTRL_POOL_WAIT) begin
            buffer_wr_bank = ~scheduler_dst_bank;
            buffer_wr_addr = pool_wr_addr;
            buffer_wr_data = pool_wr_data;
            buffer_wr_en   = pool_wr_en && buffer_wr_ready;
        end else if (act_out_valid) begin
            buffer_wr_bank = scheduler_dst_bank;
            buffer_wr_addr = engine_wr_addr;
            buffer_wr_data = act_out_data;
            buffer_wr_en   = buffer_wr_ready;
        end
    end

    assign input_load_ready = !busy && !start && buffer_wr_ready;
    assign pool_wr_ready    = buffer_wr_ready && !input_load_en && (ctrl_state == CTRL_POOL_WAIT);

    cnn_feature_buffer #(
        .DATA_BITS (ACT_BITS),
        .ADDR_BITS (FEATURE_ADDR_BITS),
        .BANK_BITS (1)
    ) u_feature_buffer (
        .clk      (clk),
        .rst      (rst),
        .rd_en    (buf_rd_en),
        .rd_bank  (feature_rd_bank),
        .rd_addr  (buf_rd_addr),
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

    // Boundary pooling orchestration & automatic continuation FSM
    always_ff @(posedge clk) begin
        if (rst) begin
            ctrl_state               <= CTRL_IDLE;
            pool_start               <= 1'b0;
            auto_restart_pending     <= 1'b0;
            resume_after_pool        <= 1'b0;
            pooled_bank_reg          <= 1'b0;
            resume_layer_idx         <= '0;
            suppress_mid_done        <= 1'b0;
            classifier_handoff_pulse <= 1'b0;
            final_pool_done_pulse    <= 1'b0;
            layer_overflow           <= 1'b0;
        end else begin
            pool_start               <= 1'b0;
            auto_restart_pending     <= 1'b0;
            resume_after_pool        <= 1'b0;
            classifier_handoff_pulse <= 1'b0;
            final_pool_done_pulse    <= 1'b0;

            if (start) begin
                layer_overflow    <= 1'b0;
                suppress_mid_done <= 1'b0;
            end else if (conv_overflow) begin
                layer_overflow    <= 1'b1;
            end

            unique case (ctrl_state)
                CTRL_IDLE: begin
                    if (start) begin
                        ctrl_state <= CTRL_CONV_ACTIVE;
                    end
                end

                CTRL_CONV_ACTIVE: begin
                    if (controller_error) begin
                        suppress_mid_done <= 1'b0;
                        ctrl_state        <= CTRL_IDLE;
                    end else if (scheduler_boundary_wait && active_needs_pool) begin
                        suppress_mid_done <= 1'b1;
                        pooled_bank_reg   <= ~scheduler_dst_bank;
                        resume_layer_idx  <= LAYER_IDX_BITS'(int'(active_layer_idx) + 1);
                        ctrl_state        <= CTRL_POOL_START;
                    end else if (scheduler_done) begin
                        suppress_mid_done <= 1'b0;
                        ctrl_state        <= CTRL_IDLE;
                    end
                end

                CTRL_POOL_START: begin
                    pool_start <= 1'b1;
                    ctrl_state <= CTRL_POOL_WAIT;
                end

                CTRL_POOL_WAIT: begin
                    if (pool_error || controller_error) begin
                        suppress_mid_done <= 1'b0;
                        ctrl_state        <= CTRL_IDLE;
                    end else if (pool_done) begin
                        if (next_layer_exists && next_layer_is_conv) begin
                            // Pool -> Conv (conv2->conv3, conv4->conv5)
                            resume_after_pool    <= 1'b1;
                            auto_restart_pending <= 1'b1;
                            ctrl_state           <= CTRL_CONV_ACTIVE;
                        end else if (next_layer_exists) begin
                            // Pool -> Classifier (conv6->classifier)
                            suppress_mid_done        <= 1'b0;
                            classifier_handoff_pulse <= 1'b1;
                            ctrl_state               <= CTRL_IDLE;
                        end else begin
                            // Final pooling stage completion
                            suppress_mid_done     <= 1'b0;
                            final_pool_done_pulse <= 1'b1;
                            ctrl_state            <= CTRL_IDLE;
                        end
                    end
                end

                default: begin
                    ctrl_state <= CTRL_IDLE;
                end
            endcase
        end
    end

endmodule
