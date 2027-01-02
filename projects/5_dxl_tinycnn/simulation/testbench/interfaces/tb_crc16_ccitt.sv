`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"
import dxl_tinycnn_config_pkg::*;

module tb_crc16_ccitt;

    logic        clk = 0;
    logic        rst;
    logic        init;
    logic        data_valid;
    logic [7:0]  data_in;
    logic [15:0] crc_out;

    int pass_count = 0;
    int fail_count = 0;

    crc16_ccitt #(
        .POLY     (CRC16_POLY),
        .INIT_VAL (CRC16_INIT),
        .XOR_OUT  (CRC16_XOR_OUT)
    ) dut (
        .clk        (clk),
        .rst        (rst),
        .init       (init),
        .data_valid (data_valid),
        .data_in    (data_in),
        .crc_out    (crc_out)
    );

    always #5 clk = ~clk;

    // Independent non-table reference for CRC-16/CCITT-FALSE
    function automatic logic [15:0] ref_crc_stream(input byte buf_bytes[]);
        logic [15:0] reg16;
        reg16 = 16'hFFFF;
        for (int i = 0; i < buf_bytes.size(); i++) begin
            reg16 = reg16 ^ ({8'h00, buf_bytes[i]} << 8);
            for (int b = 0; b < 8; b++) begin
                if (reg16[15])
                    reg16 = (reg16 << 1) ^ 16'h1021;
                else
                    reg16 = reg16 << 1;
            end
        end
        return reg16;
    endfunction

    task automatic check_eq(input string id, input logic [15:0] got, input logic [15:0] exp);
        if (got === exp) begin
            pass_count++;
            $display("[PASS] %s got=0x%04h", id, got);
        end else begin
            fail_count++;
            $error("[FAIL] %s got=0x%04h exp=0x%04h", id, got, exp);
        end
    endtask

    task automatic feed_byte(input byte b, input int gap_cycles);
        @(negedge clk);
        init       = 1'b0;
        data_valid = 1'b1;
        data_in    = b;
        @(posedge clk);
        #1;
        @(negedge clk);
        data_valid = 1'b0;
        data_in    = 8'h00;
        if (gap_cycles > 0)
            repeat (gap_cycles) @(posedge clk);
        #1;
    endtask

    task automatic pulse_init;
        @(negedge clk);
        init       = 1'b1;
        data_valid = 1'b0;
        @(posedge clk);
        #1;
        @(negedge clk);
        init = 1'b0;
        #1;
    endtask

    initial begin : main_seq
        automatic byte msg_123456789[] = '{"1","2","3","4","5","6","7","8","9"};
        automatic byte msg_00[]        = '{8'h00};
        automatic byte msg_ff[]        = '{8'hFF};
        automatic byte msg_multi[]     = '{8'h01, 8'h00, 8'h00, 8'h0C, 8'hDE, 8'hAD, 8'hBE, 8'hEF};
        automatic byte msg_pkt2[]      = '{8'h02, 8'h05, 8'h00, 8'h00};

        // CRC01: Reset returns CRC state to 0xFFFF
        rst = 1'b1; init = 1'b0; data_valid = 1'b0; data_in = 8'h00;
        repeat (3) @(posedge clk);
        #1;
        check_eq("CRC01_RESET", crc_out, 16'hFFFF);

        @(negedge clk);
        rst = 1'b0;
        @(posedge clk);
        #1;

        // CRC02: Empty transaction preserves initial CRC
        check_eq("CRC02_EMPTY", crc_out, 16'hFFFF);

        // CRC03: ASCII "123456789" -> 0x29B1
        pulse_init();
        for (int i = 0; i < msg_123456789.size(); i++)
            feed_byte(msg_123456789[i], 0);
        check_eq("CRC03_123456789", crc_out, CRC16_CHECK_123456789);

        // CRC04: Single byte 0x00
        pulse_init();
        feed_byte(msg_00[0], 0);
        check_eq("CRC04_0x00", crc_out, ref_crc_stream(msg_00));

        // CRC05: Single byte 0xFF
        pulse_init();
        feed_byte(msg_ff[0], 0);
        check_eq("CRC05_0xFF", crc_out, ref_crc_stream(msg_ff));

        // CRC06: Multi-byte stream
        pulse_init();
        for (int i = 0; i < msg_multi.size(); i++)
            feed_byte(msg_multi[i], 0);
        check_eq("CRC06_MULTI", crc_out, ref_crc_stream(msg_multi));

        // CRC07: Consecutive transaction clears prior CRC via init
        pulse_init();
        for (int i = 0; i < msg_pkt2.size(); i++)
            feed_byte(msg_pkt2[i], 0);
        check_eq("CRC07_INIT_CLEAR", crc_out, ref_crc_stream(msg_pkt2));

        // CRC08: data_valid=0 leaves CRC unchanged
        repeat (5) @(posedge clk);
        #1;
        check_eq("CRC08_HOLD_NO_VALID", crc_out, ref_crc_stream(msg_pkt2));

        // CRC09: Valid gaps between bytes preserve exact CRC
        pulse_init();
        for (int i = 0; i < msg_123456789.size(); i++)
            feed_byte(msg_123456789[i], (i % 3) + 1);
        check_eq("CRC09_GAPPED_STREAM", crc_out, 16'h29B1);

        // CRC10: Reset during calculation returns to initial value
        pulse_init();
        feed_byte(8'hA5, 0);
        feed_byte(8'h5A, 0);
        @(negedge clk);
        rst = 1'b1;
        repeat (2) @(posedge clk);
        #1;
        check_eq("CRC10_RST_MID_CALC", crc_out, 16'hFFFF);

        $display("CRC-TB SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        if (fail_count != 0)
            $fatal(1, "tb_crc16_ccitt FAILED");
        $finish;
    end

endmodule
