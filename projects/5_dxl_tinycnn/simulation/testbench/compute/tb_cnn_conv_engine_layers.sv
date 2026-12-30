`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_conv_engine_layers;

    import dxl_tinycnn_config_pkg::*;

    localparam int ACT_BITS          = `CNN_ACT_BITS;
    localparam int WEIGHT_BITS       = `CNN_WEIGHT_BITS;
    localparam int ACC_BITS          = `CNN_ACC_BITS;
    localparam int FRAC_BITS         = `CNN_FRAC_BITS;
    localparam int LAYER_IDX_BITS    = (`CNN_NUM_LAYERS > 1)    ? $clog2(`CNN_NUM_LAYERS)    : 1;
    localparam int PARAM_ADDR_BITS   = (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1;
    localparam int FEATURE_ADDR_BITS = 16;

    localparam int CONV2D_TYPE       = 1;
    localparam int RELU_TYPE         = 1;
    localparam int EXHAUSTIVE_CAP    = 4096;

    logic clk = 0;
    logic rst;
    logic start;
    logic [LAYER_IDX_BITS-1:0] layer_idx;

    logic busy, layer_done, layer_error, layer_overflow;
    logic                           feature_rd_en;
    logic [FEATURE_ADDR_BITS-1:0]   feature_rd_addr;
    logic signed [ACT_BITS-1:0]     feature_rd_data;
    logic                           feature_rd_valid;
    logic                           feature_wr_en;
    logic                           feature_wr_ready;
    logic [FEATURE_ADDR_BITS-1:0]   feature_wr_addr;
    logic signed [ACT_BITS-1:0]     feature_wr_data;
    logic [LAYER_IDX_BITS-1:0]      param_layer_idx;
    logic                           param_is_bias;
    logic [PARAM_ADDR_BITS-1:0]     param_local_addr;
    logic                           param_rd_en;
    logic signed [ACC_BITS-1:0]     param_data;
    logic                           param_valid;
    logic                           param_error;

    cnn_layer_cfg_t active_cfg;
    logic           feat_valid_q;
    logic [FEATURE_ADDR_BITS-1:0] feat_addr_q;
    logic           param_valid_q;
    logic           param_is_bias_q;
    logic [PARAM_ADDR_BITS-1:0]   param_addr_q;

    int pass_count = 0;
    int fail_count = 0;
    int layer_checked_cnt = 0;
    int layer_mismatches  = 0;

    always #5 clk = ~clk;

    cnn_conv_engine dut (
        .clk(clk), .rst(rst), .start(start), .layer_idx(layer_idx),
        .busy(busy), .layer_done(layer_done), .layer_error(layer_error), .layer_overflow(layer_overflow),
        .feature_rd_en(feature_rd_en), .feature_rd_addr(feature_rd_addr),
        .feature_rd_data(feature_rd_data), .feature_rd_valid(feature_rd_valid),
        .feature_wr_en(feature_wr_en), .feature_wr_ready(feature_wr_ready),
        .feature_wr_addr(feature_wr_addr), .feature_wr_data(feature_wr_data),
        .param_layer_idx(param_layer_idx), .param_is_bias(param_is_bias),
        .param_local_addr(param_local_addr), .param_rd_en(param_rd_en),
        .param_data(param_data), .param_valid(param_valid), .param_error(param_error)
    );

    function automatic int model_feature(input int addr);
        return (addr % 7) + 1;
    endfunction

    function automatic int model_weight(input int addr);
        return (addr % 5) - 2;
    endfunction

    function automatic int model_bias(input int addr);
        return addr - 8;
    endfunction

    always_ff @(posedge clk) begin
        if (rst) begin
            feat_valid_q     <= 1'b0;
            feat_addr_q      <= '0;
            feature_rd_valid <= 1'b0;
            feature_rd_data  <= '0;
            param_valid_q    <= 1'b0;
            param_is_bias_q  <= 1'b0;
            param_addr_q     <= '0;
            param_valid      <= 1'b0;
            param_error      <= 1'b0;
            param_data       <= '0;
        end else begin
            feat_valid_q     <= feature_rd_en;
            feat_addr_q      <= feature_rd_addr;
            feature_rd_valid <= feat_valid_q;
            if (feat_valid_q)
                feature_rd_data <= ACT_BITS'(model_feature(feat_addr_q));

            param_valid_q   <= param_rd_en;
            param_is_bias_q <= param_is_bias;
            param_addr_q    <= param_local_addr;
            param_valid     <= param_valid_q;
            param_error     <= 1'b0;
            if (param_valid_q)
                param_data <= param_is_bias_q
                    ? ACC_BITS'(model_bias(param_addr_q))
                    : ACC_BITS'(model_weight(param_addr_q));
        end
    end

    function automatic int round_nearest_cfg(input int val);
        int mag;
        if (val < 0) begin
            mag = -val;
            return -((mag + (1 << (FRAC_BITS - 1))) >>> FRAC_BITS);
        end
        return (val + (1 << (FRAC_BITS - 1))) >>> FRAC_BITS;
    endfunction

    function automatic int expected_conv_output(
        input cnn_layer_cfg_t cfg,
        input int oy,
        input int ox,
        input int oc
    );
        int ky, kx, ic;
        int iy_raw, ix_raw, iy, ix;
        int acc, q;

        acc = (cfg.use_bias != 0) ? model_bias(oc) : 0;
        for (ky = 0; ky < int'(cfg.kernel_h); ky++) begin
            for (kx = 0; kx < int'(cfg.kernel_w); kx++) begin
                iy_raw = oy * int'(cfg.stride) + ky;
                ix_raw = ox * int'(cfg.stride) + kx;
                if ((iy_raw >= int'(cfg.padding)) && (ix_raw >= int'(cfg.padding))) begin
                    iy = iy_raw - int'(cfg.padding);
                    ix = ix_raw - int'(cfg.padding);
                    if ((iy < int'(cfg.in_h)) && (ix < int'(cfg.in_w))) begin
                        for (ic = 0; ic < int'(cfg.in_ch); ic++) begin
                            acc += model_feature(((iy * int'(cfg.in_w)) + ix) * int'(cfg.in_ch) + ic)
                                 * model_weight(((((oc * int'(cfg.kernel_h) + ky) * int'(cfg.kernel_w) + kx) * int'(cfg.in_ch)) + ic));
                        end
                    end
                end
            end
        end
        q = round_nearest_cfg(acc);
        return ((cfg.activation == RELU_TYPE) && (q < 0)) ? 0 : q;
    endfunction

    function automatic bit is_sampled_coord(input cnn_layer_cfg_t cfg, input int oy, input int ox, input int oc);
        bit edge_y = (oy == 0) || (oy == int'(cfg.conv_h) - 1) || (oy == int'(cfg.conv_h) / 2);
        bit edge_x = (ox == 0) || (ox == int'(cfg.conv_w) - 1) || (ox == int'(cfg.conv_w) / 2);
        bit edge_c = (oc == 0) || (oc == int'(cfg.out_ch) - 1);
        return (edge_y && edge_x && edge_c);
    endfunction

    bit monitor_en = 1'b0;
    bit exhaustive_mode = 1'b0;
    int wr_cnt = 0;
    int checked_cnt = 0;
    int err_cnt = 0;

    always @(negedge clk) begin
        int addr, oy, ox, oc, exp_val;
        int total_elems;
        if (monitor_en && !rst && feature_wr_en && feature_wr_ready) begin
            total_elems = int'(active_cfg.conv_h) * int'(active_cfg.conv_w) * int'(active_cfg.out_ch);
            addr = int'(feature_wr_addr);
            oy   = addr / (int'(active_cfg.conv_w) * int'(active_cfg.out_ch));
            ox   = (addr / int'(active_cfg.out_ch)) % int'(active_cfg.conv_w);
            oc   = addr % int'(active_cfg.out_ch);

            if (addr >= total_elems) begin
                err_cnt++;
            end else if (exhaustive_mode || is_sampled_coord(active_cfg, oy, ox, oc)) begin
                exp_val = expected_conv_output(active_cfg, oy, ox, oc);
                checked_cnt++;
                if (feature_wr_data !== ACT_BITS'(exp_val)) begin
                    $error("[FAIL] L%0d (%0d,%0d,%0d) exp=%0d got=%0d",
                           active_cfg.layer_type, oy, ox, oc, exp_val, feature_wr_data);
                    err_cnt++;
                end
            end
            wr_cnt++;
        end
    end

    int l, cyc, total_elems;
    string mode_str;

    initial begin
        feature_wr_ready = 1'b1;
        rst = 1'b1;
        start = 1'b0;
        layer_idx = '0;
        repeat (3) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        for (l = 0; l < CNN_LAYER_COUNT; l++) begin
            active_cfg = get_layer_cfg(l);
            if (active_cfg.layer_type != CONV2D_TYPE)
                continue;

            total_elems     = int'(active_cfg.conv_h) * int'(active_cfg.conv_w) * int'(active_cfg.out_ch);
            exhaustive_mode = (total_elems <= EXHAUSTIVE_CAP);
            mode_str        = exhaustive_mode ? "EXHAUSTIVE" : "SAMPLED";

            wr_cnt = 0; checked_cnt = 0; err_cnt = 0;
            monitor_en = 1'b1;

            @(negedge clk);
            layer_idx = LAYER_IDX_BITS'(l);
            start = 1'b1;
            @(posedge clk);
            @(negedge clk);
            start = 1'b0;

            cyc = 0;
            while (!layer_done && !layer_error && (cyc < 20000000)) begin
                @(posedge clk);
                #1;
                cyc++;
            end
            monitor_en = 1'b0;

            $display("[INFO] Layer %0d (%s): mode=%s writes=%0d/%0d checked=%0d errs=%0d done=%b err=%b",
                     l, CNN_LAYER_NAMES[l], mode_str, wr_cnt, total_elems,
                     checked_cnt, err_cnt, layer_done, layer_error);

            if (layer_done && !layer_error && (wr_cnt == total_elems) && (err_cnt == 0) && (checked_cnt > 0))
                pass_count++;
            else
                fail_count++;

            // Reset between layers to avoid cross-layer state carryover
            @(negedge clk);
            rst = 1'b1;
            repeat (2) @(posedge clk);
            @(negedge clk);
            rst = 1'b0;
        end

        $display("\nMULTI-LAYER SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        if (fail_count != 0)
            $fatal(1, "Multi-layer conv verification FAILED");
        $finish;
    end

endmodule
