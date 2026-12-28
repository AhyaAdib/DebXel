`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_param_manager;

    import dxl_tinycnn_config_pkg::*;

    localparam string HEX_BASE     = "../../../../../../rtl/memory/param";
    localparam int    MAX_DEPTH    = (`CNN_TOTAL_WEIGHTS > `CNN_TOTAL_BIASES) ? `CNN_TOTAL_WEIGHTS : `CNN_TOTAL_BIASES;
    localparam int    LAYER_IDX_W  = (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;
    localparam int    LOCAL_ADDR_W = (MAX_DEPTH > 1) ? $clog2(MAX_DEPTH) : 1;
    localparam int    PARAM_BITS   = (`CNN_WEIGHT_BITS > `CNN_BIAS_BITS) ? `CNN_WEIGHT_BITS : `CNN_BIAS_BITS;

    logic clk = 0;
    logic rst;

    logic        [LAYER_IDX_W-1:0]  layer_idx;
    logic                           param_is_bias;
    logic        [LOCAL_ADDR_W-1:0] local_addr;
    logic                           rd_en;
    logic signed [PARAM_BITS-1:0]   param_data;
    logic                           param_valid;
    logic                           param_error;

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

    task automatic request_parameter(
        input int unsigned                  layer,
        input bit                           is_bias,
        input int unsigned                  address,
        input logic signed [PARAM_BITS-1:0] expected,
        input string                        test_name
    );
        @(negedge clk);
        layer_idx     = LAYER_IDX_W'(layer);
        param_is_bias = is_bias;
        local_addr    = LOCAL_ADDR_W'(address);
        rd_en         = 1'b1;
        @(posedge clk);
        #1;
        check(test_name, param_valid && !param_error && (param_data === expected));
        @(negedge clk);
        rd_en = 1'b0;
    endtask

    task automatic expect_error_or_idle(
        input int unsigned layer,
        input bit          is_bias,
        input int unsigned address,
        input bit          enable,
        input bit          expect_err,
        input string       test_name
    );
        @(negedge clk);
        layer_idx     = LAYER_IDX_W'(layer);
        param_is_bias = is_bias;
        local_addr    = LOCAL_ADDR_W'(address);
        rd_en         = enable;
        @(posedge clk);
        #1;
        check(test_name, (param_error === expect_err) && !param_valid);
        @(negedge clk);
        rd_en = 1'b0;
    endtask

    initial begin
        int unsigned l3_w_base = CNN_LAYER_WEIGHT_CNT[0] + CNN_LAYER_WEIGHT_CNT[1] + CNN_LAYER_WEIGHT_CNT[2];
        int unsigned l3_b_base = CNN_LAYER_BIAS_CNT[0]   + CNN_LAYER_BIAS_CNT[1]   + CNN_LAYER_BIAS_CNT[2];
        int unsigned l3_w_last = l3_w_base + CNN_LAYER_WEIGHT_CNT[3] - 1;
        int unsigned l3_b_last = l3_b_base + CNN_LAYER_BIAS_CNT[3] - 1;

        rst           = 1'b1;
        layer_idx     = '0;
        param_is_bias = 1'b0;
        local_addr    = '0;
        rd_en         = 1'b0;

        repeat (3) @(posedge clk);
        #1;
        check("Manager reset", !param_valid && !param_error);

        @(negedge clk);
        rst = 1'b0;

        request_parameter(0, 0, 0, PARAM_BITS'($signed(dut.u_param_rom.weight_mem[0])),           "Layer 0 first weight");
        request_parameter(0, 1, 0, PARAM_BITS'($signed(dut.u_param_rom.bias_mem[0])),             "Layer 0 first bias");
        request_parameter(3, 0, 0, PARAM_BITS'($signed(dut.u_param_rom.weight_mem[l3_w_base])),    "Layer 3 weight base translation");
        request_parameter(3, 1, 0, PARAM_BITS'($signed(dut.u_param_rom.bias_mem[l3_b_base])),      "Layer 3 bias base translation");
        request_parameter(3, 0, CNN_LAYER_WEIGHT_CNT[3]-1, PARAM_BITS'($signed(dut.u_param_rom.weight_mem[l3_w_last])), "Layer 3 last weight");
        request_parameter(3, 1, CNN_LAYER_BIAS_CNT[3]-1,   PARAM_BITS'($signed(dut.u_param_rom.bias_mem[l3_b_last])),   "Layer 3 last bias");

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
