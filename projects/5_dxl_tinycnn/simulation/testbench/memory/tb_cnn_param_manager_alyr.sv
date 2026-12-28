`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_param_manager_alyr;

    import dxl_tinycnn_config_pkg::*;

    // Relative to vivado/5_dxl_tinycnn/5_dxl_tinycnn.sim/sim_1/behav/xsim
    localparam string DEFAULT_HEX_BASE = "../../../../../../rtl/memory/param";

    localparam int unsigned MAX_DEPTH =
        (`CNN_TOTAL_WEIGHTS > `CNN_TOTAL_BIASES)
        ? `CNN_TOTAL_WEIGHTS : `CNN_TOTAL_BIASES;

    localparam int unsigned LAYER_IDX_W =
        (`CNN_NUM_LAYERS > 1) ? $clog2(`CNN_NUM_LAYERS) : 1;

    localparam int unsigned LOCAL_ADDR_W =
        (MAX_DEPTH > 1) ? $clog2(MAX_DEPTH) : 1;

    localparam int unsigned PARAM_BITS =
        (`CNN_WEIGHT_BITS > `CNN_BIAS_BITS)
        ? `CNN_WEIGHT_BITS : `CNN_BIAS_BITS;

    logic clk = 0;
    logic rst;

    logic        [LAYER_IDX_W-1:0]  layer_idx;
    logic                           param_is_bias;
    logic        [LOCAL_ADDR_W-1:0] local_addr;
    logic                           rd_en;

    logic signed [PARAM_BITS-1:0]   param_data;
    logic                           param_valid;
    logic                           param_error;

    string hex_base_path = DEFAULT_HEX_BASE;
    string weight_hex_path;
    string bias_hex_path;

    int pass_count = 0;
    int fail_count = 0;

    initial begin
        void'($value$plusargs("HEX_BASE=%s", hex_base_path));
        weight_hex_path = {hex_base_path, "/cnn_weights.hex"};
        bias_hex_path   = {hex_base_path, "/cnn_biases.hex"};
    end

    cnn_param_manager #(
        .WEIGHT_INIT_FILE ({DEFAULT_HEX_BASE, "/cnn_weights.hex"}),
        .BIAS_INIT_FILE   ({DEFAULT_HEX_BASE, "/cnn_biases.hex"})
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

    function automatic int unsigned get_weight_base(input int unsigned index);
        int unsigned base = 0;
        for (int unsigned i = 0; i < index; i++)
            base += CNN_LAYER_WEIGHT_CNT[i];
        return base;
    endfunction

    function automatic int unsigned get_bias_base(input int unsigned index);
        int unsigned base = 0;
        for (int unsigned i = 0; i < index; i++)
            base += CNN_LAYER_BIAS_CNT[i];
        return base;
    endfunction

    task automatic check_parameter(
        input int unsigned layer,
        input bit          is_bias,
        input int unsigned local_index,
        input int unsigned global_index,
        input string       label
    );
        logic signed [PARAM_BITS-1:0] expected;
        logic                          oracle_known;

        if (is_bias) begin
            oracle_known = !$isunknown(dut.u_param_rom.bias_mem[global_index]);
            expected     = PARAM_BITS'($signed(dut.u_param_rom.bias_mem[global_index]));
        end else begin
            oracle_known = !$isunknown(dut.u_param_rom.weight_mem[global_index]);
            expected     = PARAM_BITS'($signed(dut.u_param_rom.weight_mem[global_index]));
        end

        @(negedge clk);
        layer_idx     = LAYER_IDX_W'(layer);
        param_is_bias = is_bias;
        local_addr    = LOCAL_ADDR_W'(local_index);
        rd_en         = 1'b1;

        @(posedge clk);
        #1;

        check(
            label,
            oracle_known &&
            param_valid &&
            !param_error &&
            (param_data === expected)
        );

        @(negedge clk);
        rd_en = 1'b0;
    endtask

    initial begin
        // Optional override when +HEX_BASE=... is supplied to xsim
        if (hex_base_path != DEFAULT_HEX_BASE) begin
            $readmemh(weight_hex_path, dut.u_param_rom.weight_mem);
            $readmemh(bias_hex_path,   dut.u_param_rom.bias_mem);
        end

        rst           = 1'b1;
        layer_idx     = '0;
        param_is_bias = 1'b0;
        local_addr    = '0;
        rd_en         = 1'b0;

        repeat (3) @(posedge clk);
        #1;
        check("Initial reset", !param_valid && !param_error);

        @(negedge clk);
        rst = 1'b0;

        $display("\n========================================");
        $display("SEVEN-LAYER PARAMETER ADDRESS VALIDATION");
        $display("========================================");

        for (int unsigned i = 0; i < CNN_LAYER_COUNT; i++) begin
            int unsigned wb = get_weight_base(i);
            int unsigned bb = get_bias_base(i);
            int unsigned wc = CNN_LAYER_WEIGHT_CNT[i];
            int unsigned bc = CNN_LAYER_BIAS_CNT[i];

            $display("\nLayer %0d: %s", i, CNN_LAYER_NAMES[i]);

            check($sformatf("Layer %0d weight range", i), (wb + wc) <= `CNN_TOTAL_WEIGHTS);
            check($sformatf("Layer %0d bias range",   i), (bb + bc) <= `CNN_TOTAL_BIASES);

            if (i > 0) begin
                check(
                    $sformatf("Layer %0d weight contiguous", i),
                    wb == (get_weight_base(i - 1) + CNN_LAYER_WEIGHT_CNT[i - 1])
                );
                check(
                    $sformatf("Layer %0d bias contiguous", i),
                    bb == (get_bias_base(i - 1) + CNN_LAYER_BIAS_CNT[i - 1])
                );
            end

            check_parameter(i, 1'b0, 0,        wb,            $sformatf("L%0d first weight (g=%0d)",  i, wb));
            check_parameter(i, 1'b0, wc / 2,   wb + (wc / 2), $sformatf("L%0d middle weight (g=%0d)", i, wb + (wc / 2)));
            check_parameter(i, 1'b0, wc - 1,   wb + wc - 1,   $sformatf("L%0d last weight (g=%0d)",   i, wb + wc - 1));

            check_parameter(i, 1'b1, 0,        bb,            $sformatf("L%0d first bias (g=%0d)",    i, bb));
            check_parameter(i, 1'b1, bc / 2,   bb + (bc / 2), $sformatf("L%0d middle bias (g=%0d)",   i, bb + (bc / 2)));
            check_parameter(i, 1'b1, bc - 1,   bb + bc - 1,   $sformatf("L%0d last bias (g=%0d)",     i, bb + bc - 1));
        end

        check(
            "Total weight coverage",
            (get_weight_base(CNN_LAYER_COUNT - 1) + CNN_LAYER_WEIGHT_CNT[CNN_LAYER_COUNT - 1])
            == `CNN_TOTAL_WEIGHTS
        );

        check(
            "Total bias coverage",
            (get_bias_base(CNN_LAYER_COUNT - 1) + CNN_LAYER_BIAS_CNT[CNN_LAYER_COUNT - 1])
            == `CNN_TOTAL_BIASES
        );

        $display("\n========================================");
        $display("ALL-LAYER TEST SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("========================================");

        if (fail_count != 0)
            $fatal(1, "ALL-LAYER PARAMETER TEST FAILED");

        $display("[SUCCESS] ALL SEVEN LAYERS VERIFIED");
        $finish;
    end

endmodule
