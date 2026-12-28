`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_param_rom;

    // Relative to vivado/5_dxl_tinycnn/5_dxl_tinycnn.sim/sim_1/behav/xsim
    localparam string DEFAULT_WEIGHT_HEX = "../../../../../../rtl/memory/param/cnn_weights.hex";
    localparam string DEFAULT_BIAS_HEX   = "../../../../../../rtl/memory/param/cnn_biases.hex";

    localparam int WEIGHT_DEPTH  = `CNN_TOTAL_WEIGHTS;
    localparam int BIAS_DEPTH    = `CNN_TOTAL_BIASES;
    localparam int WEIGHT_ADDR_W = (WEIGHT_DEPTH > 1) ? $clog2(WEIGHT_DEPTH) : 1;
    localparam int BIAS_ADDR_W   = (BIAS_DEPTH > 1) ? $clog2(BIAS_DEPTH) : 1;

    logic clk = 0;
    logic rst;

    logic                               weight_rd_en;
    logic [WEIGHT_ADDR_W-1:0]           weight_addr;
    logic signed [`CNN_WEIGHT_BITS-1:0] weight_data;
    logic                               weight_valid;

    logic                               bias_rd_en;
    logic [BIAS_ADDR_W-1:0]             bias_addr;
    logic signed [`CNN_BIAS_BITS-1:0]   bias_data;
    logic                               bias_valid;

    string weight_hex_path = DEFAULT_WEIGHT_HEX;
    string bias_hex_path   = DEFAULT_BIAS_HEX;

    int pass_count = 0;
    int fail_count = 0;

    initial begin
        void'($value$plusargs("WEIGHT_HEX=%s", weight_hex_path));
        void'($value$plusargs("BIAS_HEX=%s", bias_hex_path));
    end

    cnn_param_rom #(
        .WEIGHT_INIT_FILE (DEFAULT_WEIGHT_HEX),
        .BIAS_INIT_FILE   (DEFAULT_BIAS_HEX)
    ) dut (
        .clk          (clk),
        .rst          (rst),
        .weight_rd_en (weight_rd_en),
        .weight_addr  (weight_addr),
        .weight_data  (weight_data),
        .weight_valid (weight_valid),
        .bias_rd_en   (bias_rd_en),
        .bias_addr    (bias_addr),
        .bias_data    (bias_data),
        .bias_valid   (bias_valid)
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

    task automatic read_weight(
        input int unsigned addr,
        input logic signed [`CNN_WEIGHT_BITS-1:0] expected
    );
        @(negedge clk);
        weight_addr  = WEIGHT_ADDR_W'(addr);
        weight_rd_en = 1'b1;
        @(posedge clk);
        #1;
        check($sformatf("Weight read address %0d", addr), weight_valid && (weight_data === expected));
        @(negedge clk);
        weight_rd_en = 1'b0;
    endtask

    task automatic read_bias(
        input int unsigned addr,
        input logic signed [`CNN_BIAS_BITS-1:0] expected
    );
        @(negedge clk);
        bias_addr  = BIAS_ADDR_W'(addr);
        bias_rd_en = 1'b1;
        @(posedge clk);
        #1;
        check($sformatf("Bias read address %0d", addr), bias_valid && (bias_data === expected));
        @(negedge clk);
        bias_rd_en = 1'b0;
    endtask

    initial begin
        // Optional runtime reload if +WEIGHT_HEX / +BIAS_HEX was passed
        if (weight_hex_path != DEFAULT_WEIGHT_HEX)
            $readmemh(weight_hex_path, dut.weight_mem);
        if (bias_hex_path != DEFAULT_BIAS_HEX)
            $readmemh(bias_hex_path, dut.bias_mem);

        rst          = 1'b1;
        weight_rd_en = 1'b0;
        bias_rd_en   = 1'b0;
        weight_addr  = '0;
        bias_addr    = '0;

        repeat (3) @(posedge clk);
        #1;
        check("Reset clears weight_valid", !weight_valid);
        check("Reset clears bias_valid", !bias_valid);

        @(negedge clk);
        rst = 1'b0;

        check("Weight memory initialized", dut.weight_mem[0] === 8'h19);
        check("Bias memory initialized",   dut.bias_mem[0]   === 32'h0000016E);

        read_weight(0, 8'h19);
        read_weight(1, 8'hD7);
        read_weight(2, 8'h1C);

        read_bias(0, 32'h0000016E);
        read_bias(1, 32'h000005D0);

        // Hold check (after a known read so `previous` is not X)
        begin
            logic signed [`CNN_WEIGHT_BITS-1:0] previous = weight_data;
            @(negedge clk);
            weight_rd_en = 1'b0;
            @(posedge clk);
            #1;
            check("Weight output holds without read enable", (weight_data === previous) && !weight_valid);
        end

        // Out-of-range check (only meaningful if WEIGHT_DEPTH/BIAS_DEPTH is not 2^W)
        @(negedge clk);
        weight_addr  = WEIGHT_ADDR_W'(WEIGHT_DEPTH);
        weight_rd_en = 1'b1;
        bias_addr    = BIAS_ADDR_W'(BIAS_DEPTH);
        bias_rd_en   = 1'b1;
        @(posedge clk);
        #1;
        if ((1 << WEIGHT_ADDR_W) != WEIGHT_DEPTH)
            check("Invalid weight address rejected", !weight_valid);
        if ((1 << BIAS_ADDR_W) != BIAS_DEPTH)
            check("Invalid bias address rejected", !bias_valid);

        @(negedge clk);
        weight_rd_en = 1'b0;
        bias_rd_en   = 1'b0;

        // Reset clears valids
        @(negedge clk);
        rst = 1'b1;
        @(posedge clk);
        #1;
        check("Reset clears both valid signals", !weight_valid && !bias_valid);

        $display("\n==================================");
        $display("ROM TEST SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("==================================");
        if (fail_count != 0)
            $fatal(1, "ROM TEST FAILED");
        $finish;
    end

endmodule
