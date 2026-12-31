`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_feature_buffer;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned DATA_BITS = `CNN_ACT_BITS;
    localparam int unsigned ADDR_BITS = 16;
    localparam int unsigned BANK_BITS = 2; // Wider than 1 bit to inject invalid bank IDs (FB15)

    localparam logic signed [DATA_BITS-1:0] DATA_MIN =
        -(signed'({{(DATA_BITS-1){1'b0}}, 1'b1}));
    localparam logic signed [DATA_BITS-1:0] DATA_MAX =
        signed'({1'b0, {(DATA_BITS-1){1'b1}}});

    logic clk = 0;
    logic rst;

    logic                        rd_en;
    logic [BANK_BITS-1:0]        rd_bank;
    logic [ADDR_BITS-1:0]        rd_addr;
    logic signed [DATA_BITS-1:0] rd_data;
    logic                        rd_valid;
    logic                        rd_error;

    logic                        wr_en;
    logic [BANK_BITS-1:0]        wr_bank;
    logic [ADDR_BITS-1:0]        wr_addr;
    logic signed [DATA_BITS-1:0] wr_data;
    logic                        wr_ready;
    logic                        wr_error;

    int pass_count = 0;
    int fail_count = 0;

    cnn_feature_buffer #(
        .DATA_BITS (DATA_BITS),
        .ADDR_BITS (ADDR_BITS),
        .BANK_BITS (BANK_BITS)
    ) dut (
        .clk      (clk),
        .rst      (rst),
        .rd_en    (rd_en),
        .rd_bank  (rd_bank),
        .rd_addr  (rd_addr),
        .rd_data  (rd_data),
        .rd_valid (rd_valid),
        .rd_error (rd_error),
        .wr_en    (wr_en),
        .wr_bank  (wr_bank),
        .wr_addr  (wr_addr),
        .wr_data  (wr_data),
        .wr_ready (wr_ready),
        .wr_error (wr_error)
    );

    always #5 clk = ~clk;

    function automatic int unsigned expected_derived_depth();
        int unsigned max_elems;
        int unsigned elems;
        max_elems = `CNN_INPUT_H * `CNN_INPUT_W * `CNN_INPUT_CHANNELS;
        for (int unsigned i = 0; i < CNN_LAYER_COUNT; i++) begin
            if (CNN_LAYERS[i].layer_type == 1) begin
                elems = CNN_LAYERS[i].conv_h * CNN_LAYERS[i].conv_w * CNN_LAYERS[i].out_ch;
                if (elems > max_elems)
                    max_elems = elems;
            end
        end
        return max_elems;
    endfunction

    task automatic check(input string name, input logic condition);
        if (condition === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", name);
        end else begin
            fail_count++;
            $error("[FAIL] %s", name);
        end
    endtask

    task automatic write_word(
        input logic [BANK_BITS-1:0]        bank,
        input logic [ADDR_BITS-1:0]        addr,
        input logic signed [DATA_BITS-1:0] data
    );
        @(negedge clk);
        wr_en   = 1'b1;
        wr_bank = bank;
        wr_addr = addr;
        wr_data = data;
        @(posedge clk);
        #1;
        wr_en   = 1'b0;
    endtask

    task automatic read_word(
        input logic [BANK_BITS-1:0]        bank,
        input logic [ADDR_BITS-1:0]        addr,
        input logic signed [DATA_BITS-1:0] expected
    );
        @(negedge clk);
        rd_en   = 1'b1;
        rd_bank = bank;
        rd_addr = addr;
        @(posedge clk);
        #1;
        check($sformatf("Read valid bank=%0d addr=%0d", bank, addr), rd_valid);
        check($sformatf("Read data bank=%0d addr=%0d", bank, addr), rd_data === expected);
        rd_en   = 1'b0;
    endtask

    localparam int unsigned EXP_DEPTH = expected_derived_depth();
    localparam logic signed [DATA_BITS-1:0] VAL_A0   = DATA_BITS'(25);
    localparam logic signed [DATA_BITS-1:0] VAL_B0   = -DATA_BITS'(12);
    localparam logic signed [DATA_BITS-1:0] VAL_A10  = DATA_BITS'(100);
    localparam logic signed [DATA_BITS-1:0] VAL_B10  = -DATA_BITS'(100);
    localparam logic signed [DATA_BITS-1:0] VAL_OLD  = DATA_BITS'(40);
    localparam logic signed [DATA_BITS-1:0] VAL_NEW  = DATA_BITS'(90);
    localparam logic signed [DATA_BITS-1:0] VAL_B2B0 = DATA_BITS'(11);
    localparam logic signed [DATA_BITS-1:0] VAL_B2B1 = DATA_BITS'(22);
    localparam logic signed [DATA_BITS-1:0] VAL_TAIL = -DATA_BITS'(55);
    localparam logic signed [DATA_BITS-1:0] VAL_INJ  = DATA_BITS'(77);
    localparam logic signed [DATA_BITS-1:0] VAL_BADB = DATA_BITS'(50);

    initial begin
        $display("\n======================================");
        $display("CNN FEATURE BUFFER TEST (ACT_BITS=%0d, EXP_DEPTH=%0d, DUT_DEPTH=%0d)",
                 DATA_BITS, EXP_DEPTH, dut.DEPTH);
        $display("======================================");

        check("Config derived DEPTH matches lsi_level2_3 pkg", dut.DEPTH == EXP_DEPTH);

        rst     = 1'b1;
        rd_en   = 1'b0;
        rd_bank = '0;
        rd_addr = '0;
        wr_en   = 1'b0;
        wr_bank = '0;
        wr_addr = '0;
        wr_data = '0;

        repeat (3) @(posedge clk);
        #1;

        // FB01: Reset clears control/read outputs
        check("FB01 Reset clears rd_valid", !rd_valid);
        check("FB01 Reset clears rd_error", !rd_error);
        check("FB01 Reset clears rd_data",  rd_data === '0);

        @(negedge clk);
        rst = 1'b0;

        // FB02 & FB03: Write Bank A / Bank B
        write_word(BANK_BITS'(0), ADDR_BITS'(0), VAL_A0);
        check("FB02 Bank A write accepted", wr_ready && !wr_error);

        write_word(BANK_BITS'(1), ADDR_BITS'(0), VAL_B0);
        check("FB03 Bank B write accepted", wr_ready && !wr_error);

        // FB04 & FB05: Read Bank A / Bank B
        read_word(BANK_BITS'(0), ADDR_BITS'(0), VAL_A0);
        read_word(BANK_BITS'(1), ADDR_BITS'(0), VAL_B0);

        // FB06: Bank isolation at same address
        write_word(BANK_BITS'(0), ADDR_BITS'(10), VAL_A10);
        write_word(BANK_BITS'(1), ADDR_BITS'(10), VAL_B10);
        read_word(BANK_BITS'(0), ADDR_BITS'(10), VAL_A10);
        read_word(BANK_BITS'(1), ADDR_BITS'(10), VAL_B10);

        // FB07: Synchronous 1-cycle read (drain prior rd_valid first)
        @(negedge clk);
        rd_en = 1'b0;
        @(posedge clk);
        #1;
        check("FB07 Idle before request", !rd_valid);

        @(negedge clk);
        rd_en   = 1'b1;
        rd_bank = BANK_BITS'(0);
        rd_addr = ADDR_BITS'(0);
        #1;
        check("FB07 No asynchronous valid", !rd_valid);
        @(posedge clk);
        #1;
        check("FB07 Clocked valid", rd_valid);
        check("FB07 Clocked data",  rd_data === VAL_A0);

        // FB08: Read disabled deasserts rd_valid
        @(negedge clk);
        rd_en = 1'b0;
        @(posedge clk);
        #1;
        check("FB08 Valid deasserted", !rd_valid);

        // FB09: Read-first collision on same bank & address
        write_word(BANK_BITS'(0), ADDR_BITS'(20), VAL_OLD);
        @(negedge clk);
        rd_en   = 1'b1;
        rd_bank = BANK_BITS'(0);
        rd_addr = ADDR_BITS'(20);
        wr_en   = 1'b1;
        wr_bank = BANK_BITS'(0);
        wr_addr = ADDR_BITS'(20);
        wr_data = VAL_NEW;
        @(posedge clk);
        #1;
        check("FB09 Collision returns old data", rd_data === VAL_OLD);
        @(negedge clk);
        rd_en = 1'b0;
        wr_en = 1'b0;
        read_word(BANK_BITS'(0), ADDR_BITS'(20), VAL_NEW);

        // FB10: Back-to-back reads
        write_word(BANK_BITS'(0), ADDR_BITS'(30), VAL_B2B0);
        write_word(BANK_BITS'(0), ADDR_BITS'(31), VAL_B2B1);
        @(negedge clk);
        rd_en   = 1'b1;
        rd_bank = BANK_BITS'(0);
        rd_addr = ADDR_BITS'(30);
        @(posedge clk);
        #1;
        check("FB10 First back-to-back read", rd_data === VAL_B2B0);
        @(negedge clk);
        rd_addr = ADDR_BITS'(31);
        @(posedge clk);
        #1;
        check("FB10 Second back-to-back read", rd_data === VAL_B2B1);
        @(negedge clk);
        rd_en = 1'b0;

        // FB11 & FB12: Boundary addresses (0 and DEPTH-1)
        read_word(BANK_BITS'(0), ADDR_BITS'(0), VAL_A0);
        write_word(BANK_BITS'(0), ADDR_BITS'(dut.DEPTH - 1), VAL_TAIL);
        read_word(BANK_BITS'(0), ADDR_BITS'(dut.DEPTH - 1), VAL_TAIL);

        // FB13: Invalid read address (DEPTH)
        @(negedge clk);
        rd_en   = 1'b1;
        rd_bank = BANK_BITS'(0);
        rd_addr = ADDR_BITS'(dut.DEPTH);
        @(posedge clk);
        #1;
        check("FB13 Invalid read error",     rd_error);
        check("FB13 Invalid read not valid", !rd_valid);
        @(negedge clk);
        rd_en = 1'b0;

        // FB14: Invalid write address (DEPTH)
        @(negedge clk);
        wr_en   = 1'b1;
        wr_bank = BANK_BITS'(0);
        wr_addr = ADDR_BITS'(dut.DEPTH);
        wr_data = VAL_INJ;
        #1;
        check("FB14 Invalid write not ready", !wr_ready);
        @(posedge clk);
        #1;
        check("FB14 Invalid write error",     wr_error);
        @(negedge clk);
        wr_en = 1'b0;

        // FB15: Invalid bank ID (2)
        @(negedge clk);
        rd_en   = 1'b1;
        rd_bank = BANK_BITS'(2);
        rd_addr = ADDR_BITS'(0);
        wr_en   = 1'b1;
        wr_bank = BANK_BITS'(2);
        wr_addr = ADDR_BITS'(0);
        wr_data = VAL_BADB;
        #1;
        check("FB15 Invalid bank write not ready", !wr_ready);
        @(posedge clk);
        #1;
        check("FB15 Invalid bank read error",      rd_error);
        check("FB15 Invalid bank write error",     wr_error);
        @(negedge clk);
        rd_en = 1'b0;
        wr_en = 1'b0;

        // FB16: Signed min/max preservation at CNN_ACT_BITS width
        write_word(BANK_BITS'(0), ADDR_BITS'(40), DATA_MIN);
        write_word(BANK_BITS'(0), ADDR_BITS'(41), DATA_MAX);
        read_word(BANK_BITS'(0), ADDR_BITS'(40), DATA_MIN);
        read_word(BANK_BITS'(0), ADDR_BITS'(41), DATA_MAX);

        $display("\n======================================");
        $display("FEATURE BUFFER SUMMARY: PASS=%0d FAIL=%0d (DEPTH=%0d)",
                 pass_count, fail_count, dut.DEPTH);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "FEATURE BUFFER TEST FAILED");

        $finish;
    end

    initial begin
        #100000;
        $fatal(1, "FEATURE BUFFER TEST TIMEOUT");
    end

endmodule
