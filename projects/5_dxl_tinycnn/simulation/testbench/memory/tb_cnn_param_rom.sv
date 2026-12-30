`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_param_rom;

    localparam string HEX_BASE = "../../../../../../rtl/memory/param";

    localparam int unsigned W_ADDR_W =
        (`CNN_TOTAL_WEIGHTS > 1) ? $clog2(`CNN_TOTAL_WEIGHTS) : 1;
    localparam int unsigned B_ADDR_W =
        (`CNN_TOTAL_BIASES > 1) ? $clog2(`CNN_TOTAL_BIASES) : 1;

    logic clk = 0;
    logic rst;

    logic                               weight_rd_en;
    logic [W_ADDR_W-1:0]                weight_addr;
    logic signed [`CNN_WEIGHT_BITS-1:0] weight_data;
    logic                               weight_valid;

    logic                               bias_rd_en;
    logic [B_ADDR_W-1:0]                bias_addr;
    logic signed [`CNN_BIAS_BITS-1:0]   bias_data;
    logic                               bias_valid;

    int pass_count = 0;
    int fail_count = 0;

    always #5 clk = ~clk;

    cnn_param_rom #(
        .WEIGHT_INIT_FILE ({HEX_BASE, "/cnn_weights.hex"}),
        .BIAS_INIT_FILE   ({HEX_BASE, "/cnn_biases.hex"})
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

    initial begin
        check_hex_file({HEX_BASE, "/cnn_weights.hex"}, "weights");
        check_hex_file({HEX_BASE, "/cnn_biases.hex"},  "biases");

        rst = 1'b1;
        weight_rd_en = 1'b0; weight_addr = '0;
        bias_rd_en   = 1'b0; bias_addr   = '0;

        repeat (3) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // Read index 0 on both weight and bias ports (1-cycle synchronous read)
        @(negedge clk);
        weight_addr  = '0;
        bias_addr    = '0;
        weight_rd_en = 1'b1;
        bias_rd_en   = 1'b1;
        @(posedge clk);
        #1;
        if (weight_valid && bias_valid &&
            (^weight_data !== 1'bx) && (^bias_data !== 1'bx)) begin
            $display("[PASS] ROM index 0 initialized (w=%0d, b=%0d)", weight_data, bias_data);
            pass_count++;
        end else begin
            $error("[FAIL] ROM index 0 check (wv=%b bv=%b w=%h b=%h)",
                   weight_valid, bias_valid, weight_data, bias_data);
            fail_count++;
        end

        // Read last entries on both ports
        @(negedge clk);
        weight_addr  = W_ADDR_W'(`CNN_TOTAL_WEIGHTS - 1);
        bias_addr    = B_ADDR_W'(`CNN_TOTAL_BIASES  - 1);
        weight_rd_en = 1'b1;
        bias_rd_en   = 1'b1;
        @(posedge clk);
        #1;
        if (weight_valid && bias_valid &&
            (^weight_data !== 1'bx) && (^bias_data !== 1'bx)) begin
            $display("[PASS] ROM tail initialized (w=%0d, b=%0d)", weight_data, bias_data);
            pass_count++;
        end else begin
            $error("[FAIL] ROM tail check (wv=%b bv=%b w=%h b=%h)",
                   weight_valid, bias_valid, weight_data, bias_data);
            fail_count++;
        end

        @(negedge clk);
        weight_rd_en = 1'b0;
        bias_rd_en   = 1'b0;

        $display("\nROM INTEGRITY SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        if (fail_count != 0)
            $fatal(1, "ROM initialization check FAILED");
        $finish;
    end

endmodule
