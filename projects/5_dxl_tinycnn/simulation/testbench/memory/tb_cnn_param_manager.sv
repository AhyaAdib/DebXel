`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_param_manager;

    import dxl_tinycnn_config_pkg::*;

    localparam string HEX_BASE      = "../../../../../../rtl/memory/param";
    localparam int    PARAM_LATENCY = 1; // 1-cycle synchronous ROM/manager read
    localparam int    MAX_DEPTH     = (`CNN_TOTAL_WEIGHTS > `CNN_TOTAL_BIASES) ? `CNN_TOTAL_WEIGHTS : `CNN_TOTAL_BIASES;
    localparam int    LAYER_IDX_W   = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;
    localparam int    LOCAL_ADDR_W  = (MAX_DEPTH > 1) ? $clog2(MAX_DEPTH) : 1;
    localparam int    PARAM_BITS    = (`CNN_WEIGHT_BITS > `CNN_BIAS_BITS) ? `CNN_WEIGHT_BITS : `CNN_BIAS_BITS;

    logic clk = 0;
    logic rst;

    logic        [LAYER_IDX_W-1:0]  layer_idx;
    logic                           param_is_bias;
    logic        [LOCAL_ADDR_W-1:0] local_addr;
    logic                           rd_en;
    logic signed [PARAM_BITS-1:0]   param_data;
    logic                           param_valid;
    logic                           param_error;

    logic signed [`CNN_WEIGHT_BITS-1:0] expected_weights [0:`CNN_TOTAL_WEIGHTS-1];
    logic signed [`CNN_BIAS_BITS-1:0]   expected_biases  [0:`CNN_TOTAL_BIASES-1];

    int pass_count = 0;
    int fail_count = 0;

    cnn_param_manager #(
        .WEIGHT_INIT_FILE ({HEX_BASE, "/cnn_weights.hex"}),
        .BIAS_INIT_FILE   ({HEX_BASE, "/cnn_biases.hex"})
    ) dut (
        .clk           (clk),
        .rst           (rst),
        .layer_idx     (layer_idx),
        .param_is_bias (param_is_bias),
        .local_addr    (local_addr),
        .rd_en         (rd_en),
        .param_data    (param_data),
        .param_valid   (param_valid),
        .param_error   (param_error)
    );

    always #5 clk = ~clk;

    task automatic check(input string name, input bit condition);
        if (condition) begin
            $display("[PASS] %s", name);
            pass_count++;
        end else begin
            $error("[FAIL] %s", name);
            fail_count++;
        end
    endtask

    task automatic check_hex_file(input string path, input string label);
        int fd;
        begin
            fd = $fopen(path, "r");
            if (fd == 0) begin
                $error("[FAIL] Missing ROM hex file (%s): %s", label, path);
                fail_count++;
            end else begin
                $fclose(fd);
                $display("[PASS] Found ROM hex file (%s): %s", label, path);
                pass_count++;
            end
        end
    endtask

    task automatic wait_read_response(
        output bit got_valid,
        output bit got_error
    );
        int wait_cyc;
        begin
            got_valid = 1'b0;
            got_error = 1'b0;
            wait_cyc  = 0;

            repeat (PARAM_LATENCY) @(posedge clk);
            #1;

            while (!param_valid && !param_error && (wait_cyc < 8)) begin
                @(posedge clk);
                #1;
                wait_cyc++;
            end

            got_valid = param_valid;
            got_error = param_error;
        end
    endtask

    task automatic request_parameter(
        input int unsigned                  layer,
        input bit                           is_bias,
        input int unsigned                  address,
        input logic signed [PARAM_BITS-1:0] expected,
        input string                        test_name
    );
        bit got_valid;
        bit got_error;
        begin
            @(negedge clk);
            layer_idx     = LAYER_IDX_W'(layer);
            param_is_bias = is_bias;
            local_addr    = LOCAL_ADDR_W'(address);
            rd_en         = 1'b1;

            wait_read_response(got_valid, got_error);
            check(test_name,
                  got_valid && !got_error &&
                  (^param_data !== 1'bx) &&
                  (param_data === expected));

            @(negedge clk);
            rd_en = 1'b0;
        end
    endtask

    task automatic expect_error_or_idle(
        input int unsigned layer,
        input bit          is_bias,
        input int unsigned address,
        input bit          enable,
        input bit          expect_err,
        input string       test_name
    );
        bit got_valid;
        bit got_error;
        begin
            @(negedge clk);
            layer_idx     = LAYER_IDX_W'(layer);
            param_is_bias = is_bias;
            local_addr    = LOCAL_ADDR_W'(address);
            rd_en         = enable;

            if (!enable) begin
                repeat (PARAM_LATENCY) @(posedge clk);
                #1;
                check(test_name, (param_error === 1'b0) && !param_valid);
            end else begin
                wait_read_response(got_valid, got_error);
                check(test_name, (got_error === expect_err) && !got_valid);
            end

            @(negedge clk);
            rd_en = 1'b0;
        end
    endtask

    function automatic int unsigned layer_weight_base(input int unsigned layer);
        int unsigned base;
        int unsigned i;
        begin
            base = 0;
            for (i = 0; i < layer; i++)
                base += CNN_LAYER_WEIGHT_CNT[i];
            return base;
        end
    endfunction

    function automatic int unsigned layer_bias_base(input int unsigned layer);
        int unsigned base;
        int unsigned i;
        begin
            base = 0;
            for (i = 0; i < layer; i++)
                base += CNN_LAYER_BIAS_CNT[i];
            return base;
        end
    endfunction

    initial begin
        int unsigned layer;
        int unsigned w_base;
        int unsigned b_base;
        int unsigned l3_w_base;
        int unsigned l3_b_base;
        int unsigned l3_w_last;
        int unsigned l3_b_last;
        int unsigned mid_w_idx;
        int unsigned mid_b_idx;

        rst           = 1'b1;
        layer_idx     = '0;
        param_is_bias = 1'b0;
        local_addr    = '0;
        rd_en         = 1'b0;

        check_hex_file({HEX_BASE, "/cnn_weights.hex"}, "weights");
        check_hex_file({HEX_BASE, "/cnn_biases.hex"},  "biases");

        for (int w = 0; w < `CNN_TOTAL_WEIGHTS; w++) expected_weights[w] = 'x;
        for (int b = 0; b < `CNN_TOTAL_BIASES;  b++) expected_biases[b]  = 'x;

        $readmemh({HEX_BASE, "/cnn_weights.hex"}, expected_weights);
        $readmemh({HEX_BASE, "/cnn_biases.hex"},  expected_biases);

        check("Reference weights loaded (no X at idx 0/last)",
              (^expected_weights[0] !== 1'bx) &&
              (^expected_weights[`CNN_TOTAL_WEIGHTS-1] !== 1'bx));
        check("Reference biases loaded (no X at idx 0/last)",
              (^expected_biases[0] !== 1'bx) &&
              (^expected_biases[`CNN_TOTAL_BIASES-1] !== 1'bx));

        repeat (3) @(posedge clk);
        #1;
        check("Manager reset", !param_valid && !param_error);

        @(negedge clk);
        rst = 1'b0;

        // Layer 0 and Layer 3 boundary checks
        l3_w_base = layer_weight_base(3);
        l3_b_base = layer_bias_base(3);
        l3_w_last = l3_w_base + CNN_LAYER_WEIGHT_CNT[3] - 1;
        l3_b_last = l3_b_base + CNN_LAYER_BIAS_CNT[3] - 1;

        request_parameter(0, 0, 0, PARAM_BITS'($signed(expected_weights[0])),
                          "Layer 0 first weight");
        request_parameter(0, 1, 0, PARAM_BITS'($signed(expected_biases[0])),
                          "Layer 0 first bias");
        request_parameter(3, 0, 0, PARAM_BITS'($signed(expected_weights[l3_w_base])),
                          "Layer 3 weight base translation");
        request_parameter(3, 1, 0, PARAM_BITS'($signed(expected_biases[l3_b_base])),
                          "Layer 3 bias base translation");
        request_parameter(3, 0, CNN_LAYER_WEIGHT_CNT[3]-1, PARAM_BITS'($signed(expected_weights[l3_w_last])),
                          "Layer 3 last weight");
        request_parameter(3, 1, CNN_LAYER_BIAS_CNT[3]-1,   PARAM_BITS'($signed(expected_biases[l3_b_last])),
                          "Layer 3 last bias");

        // Sweep first/middle/last across all configured layers
        for (layer = 0; layer < CNN_LAYER_COUNT; layer++) begin
            w_base = layer_weight_base(layer);
            b_base = layer_bias_base(layer);

            if (CNN_LAYER_WEIGHT_CNT[layer] > 0) begin
                mid_w_idx = CNN_LAYER_WEIGHT_CNT[layer] / 2;
                request_parameter(layer, 1'b0, 0,
                                  PARAM_BITS'($signed(expected_weights[w_base])),
                                  $sformatf("L%0d first weight", layer));
                request_parameter(layer, 1'b0, mid_w_idx,
                                  PARAM_BITS'($signed(expected_weights[w_base + mid_w_idx])),
                                  $sformatf("L%0d middle weight", layer));
                request_parameter(layer, 1'b0, CNN_LAYER_WEIGHT_CNT[layer] - 1,
                                  PARAM_BITS'($signed(expected_weights[w_base + CNN_LAYER_WEIGHT_CNT[layer] - 1])),
                                  $sformatf("L%0d last weight", layer));
            end

            if (CNN_LAYER_BIAS_CNT[layer] > 0) begin
                mid_b_idx = CNN_LAYER_BIAS_CNT[layer] / 2;
                request_parameter(layer, 1'b1, 0,
                                  PARAM_BITS'($signed(expected_biases[b_base])),
                                  $sformatf("L%0d first bias", layer));
                request_parameter(layer, 1'b1, mid_b_idx,
                                  PARAM_BITS'($signed(expected_biases[b_base + mid_b_idx])),
                                  $sformatf("L%0d middle bias", layer));
                request_parameter(layer, 1'b1, CNN_LAYER_BIAS_CNT[layer] - 1,
                                  PARAM_BITS'($signed(expected_biases[b_base + CNN_LAYER_BIAS_CNT[layer] - 1])),
                                  $sformatf("L%0d last bias", layer));
            end
        end

        // Bounds & idle checks
        expect_error_or_idle(0,               0, CNN_LAYER_WEIGHT_CNT[0], 1'b1, 1'b1, "Invalid local weight rejected");
        expect_error_or_idle(0,               1, CNN_LAYER_BIAS_CNT[0],   1'b1, 1'b1, "Invalid local bias rejected");
        expect_error_or_idle(`CNN_NUM_LAYERS, 0, 0,                       1'b1, 1'b1, "Invalid layer rejected");
        expect_error_or_idle(0,               0, 0,                       1'b0, 1'b0, "Disabled request does not return valid");

        $display("\n==================================");
        $display("PARAM MANAGER TEST SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("==================================");
        if (fail_count != 0)
            $fatal(1, "PARAM MANAGER TEST FAILED");
        $finish;
    end

endmodule
