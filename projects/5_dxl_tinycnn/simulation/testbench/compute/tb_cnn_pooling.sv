`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module tb_cnn_pooling;

    import dxl_tinycnn_config_pkg::*;

    localparam int unsigned DATA_BITS  = `CNN_ACT_BITS;
    localparam int unsigned ADDR_BITS  = 16;
    localparam int unsigned MEM_DEPTH  = 16384; // Matches single-bank capacity

    localparam logic signed [DATA_BITS-1:0] MIN_SIGNED =
        $signed({1'b1, {(DATA_BITS-1){1'b0}}});
    localparam logic signed [DATA_BITS-1:0] MAX_SIGNED =
        $signed({1'b0, {(DATA_BITS-1){1'b1}}});

    logic                        clk = 0;
    logic                        rst;

    logic                        start;
    int unsigned                 in_h;
    int unsigned                 in_w;
    int unsigned                 channels;
    int unsigned                 pool_type;
    int unsigned                 pool_h;
    int unsigned                 pool_w;
    int unsigned                 pool_stride;
    int unsigned                 out_h_override;
    int unsigned                 out_w_override;

    logic                        busy;
    logic                        done;
    logic                        error;

    logic                        rd_en;
    logic [ADDR_BITS-1:0]        rd_addr;
    logic signed [DATA_BITS-1:0] rd_data;
    logic                        rd_valid;
    logic                        rd_error;

    logic                        wr_en;
    logic [ADDR_BITS-1:0]        wr_addr;
    logic signed [DATA_BITS-1:0] wr_data;
    logic                        wr_ready;
    logic                        wr_error;

    // Backing memories for synchronous read/write checks
    logic signed [DATA_BITS-1:0] src_mem [0:MEM_DEPTH-1];
    logic signed [DATA_BITS-1:0] dst_mem [0:MEM_DEPTH-1];
    logic                        dst_written [0:MEM_DEPTH-1];

    // Fault-injection controls
    bit inject_rd_err_on_addr;
    int unsigned inject_rd_err_addr;
    bit inject_wr_err_on_addr;
    int unsigned inject_wr_err_addr;
    int stall_wr_cycles_remaining;
    int wr_stall_count;
    int done_pulses;
    int err_pulses;

    int pass_count = 0;
    int fail_count = 0;

    cnn_pooling #(
        .DATA_BITS (DATA_BITS),
        .ADDR_BITS (ADDR_BITS)
    ) dut (
        .clk            (clk),
        .rst            (rst),
        .start          (start),
        .in_h           (in_h),
        .in_w           (in_w),
        .channels       (channels),
        .pool_type      (pool_type),
        .pool_h         (pool_h),
        .pool_w         (pool_w),
        .pool_stride    (pool_stride),
        .out_h_override (out_h_override),
        .out_w_override (out_w_override),
        .busy           (busy),
        .done           (done),
        .error          (error),
        .rd_en          (rd_en),
        .rd_addr        (rd_addr),
        .rd_data        (rd_data),
        .rd_valid       (rd_valid),
        .rd_error       (rd_error),
        .wr_en          (wr_en),
        .wr_addr        (wr_addr),
        .wr_data        (wr_data),
        .wr_ready       (wr_ready),
        .wr_error       (wr_error)
    );

    always #5 clk = ~clk;

    // Combinational write-error check so cnn_pooling observes wr_error in ST_WR_WAIT
    always_comb begin
        wr_error = 1'b0;
        if (!rst && wr_en) begin
            if (int'(wr_addr) >= MEM_DEPTH)
                wr_error = 1'b1;
            else if (inject_wr_err_on_addr && (int'(wr_addr) == int'(inject_wr_err_addr)))
                wr_error = 1'b1;
        end
    end

    // Synchronous 1-cycle feature-buffer read + write backpressure/commit model
    always_ff @(posedge clk) begin
        if (rst) begin
            rd_data  <= '0;
            rd_valid <= 1'b0;
            rd_error <= 1'b0;
            wr_ready <= 1'b1;
        end else begin
            rd_valid <= 1'b0;
            rd_error <= 1'b0;

            if (rd_en) begin
                if (int'(rd_addr) >= MEM_DEPTH) begin
                    rd_error <= 1'b1;
                end else if (inject_rd_err_on_addr && (int'(rd_addr) == int'(inject_rd_err_addr))) begin
                    rd_error <= 1'b1;
                end else begin
                    rd_data  <= src_mem[int'(rd_addr)];
                    rd_valid <= 1'b1;
                end
            end

            if (wr_en && (stall_wr_cycles_remaining > 0)) begin
                wr_ready <= 1'b0;
                wr_stall_count++;
                stall_wr_cycles_remaining--;
            end else begin
                wr_ready <= 1'b1;
            end

            if (wr_en && wr_ready && !wr_error) begin
                if (int'(wr_addr) < MEM_DEPTH) begin
                    dst_mem[int'(wr_addr)]     <= wr_data;
                    dst_written[int'(wr_addr)] <= 1'b1;
                end
            end
        end
    end

    always @(negedge clk) begin
        if (!rst) begin
            if (done)  done_pulses++;
            if (error) err_pulses++;
        end
    end

    task automatic check(input string name, input logic cond);
        if (cond === 1'b1) begin
            pass_count++;
            $display("[PASS] %s", name);
        end else begin
            fail_count++;
            $error("[FAIL] %s (busy=%b done=%b err=%b rd_err=%b wr_err=%b)",
                     name, busy, done, error, rd_error, wr_error);
        end
    endtask

    task automatic clear_memories_and_faults();
        for (int i = 0; i < MEM_DEPTH; i++) begin
            src_mem[i]     = '0;
            dst_mem[i]     = '0;
            dst_written[i] = 1'b0;
        end
        inject_rd_err_on_addr     = 1'b0;
        inject_rd_err_addr        = 0;
        inject_wr_err_on_addr     = 1'b0;
        inject_wr_err_addr        = 0;
        stall_wr_cycles_remaining = 0;
        wr_stall_count            = 0;
        done_pulses               = 0;
        err_pulses                = 0;
    endtask

    task automatic run_pool_expect_pass(
        input string       id_label,
        input int unsigned h_in,
        input int unsigned w_in,
        input int unsigned ch,
        input int unsigned ptype,
        input int unsigned ph,
        input int unsigned pw,
        input int unsigned stride,
        input int unsigned h_ov = 0,
        input int unsigned w_ov = 0,
        input int          max_cycles = 20_000_000
    );
        int unsigned exp_h, exp_w;
        int cyc = 0;
        logic signed [DATA_BITS-1:0] exp_val;
        int mismatches = 0;
        int out_of_range_writes = 0;

        done_pulses = 0;
        err_pulses  = 0;

        @(negedge clk);
        in_h           = h_in;
        in_w           = w_in;
        channels       = ch;
        pool_type      = ptype;
        pool_h         = ph;
        pool_w         = pw;
        pool_stride    = stride;
        out_h_override = h_ov;
        out_w_override = w_ov;
        start          = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;

        while ((done_pulses == 0) && (err_pulses == 0) && (cyc < max_cycles)) begin
            @(posedge clk);
            cyc++;
            exp_h = (h_ov != 0) ? h_ov : ((h_in + stride - 1) / stride);
            exp_w = (w_ov != 0) ? w_ov : ((w_in + stride - 1) / stride);
            if (wr_en && (int'(wr_addr) >= int'(exp_h * exp_w * ch))) begin
                out_of_range_writes++;
            end
        end

        check({id_label, " completes with done=1"}, (done_pulses == 1) && (err_pulses == 0));
        check({id_label, " no out-of-range writes"}, out_of_range_writes == 0);

        if (ptype == 1) begin
            exp_h = (h_ov != 0) ? h_ov : ((h_in + stride - 1) / stride);
            exp_w = (w_ov != 0) ? w_ov : ((w_in + stride - 1) / stride);

            for (int unsigned oy = 0; oy < exp_h; oy++) begin
                for (int unsigned ox = 0; ox < exp_w; ox++) begin
                    for (int unsigned c = 0; c < ch; c++) begin
                        logic signed [DATA_BITS-1:0] ref_max;
                        int unsigned dst_idx;
                        ref_max = MIN_SIGNED;
                        for (int unsigned wy = 0; wy < ph; wy++) begin
                            for (int unsigned wx = 0; wx < pw; wx++) begin
                                int unsigned sy = oy * stride + wy;
                                int unsigned sx = ox * stride + wx;
                                if ((sy < h_in) && (sx < w_in)) begin
                                    logic signed [DATA_BITS-1:0] s_val;
                                    s_val = src_mem[((sy * w_in) + sx) * ch + c];
                                    if (s_val > ref_max) ref_max = s_val;
                                end
                            end
                        end
                        exp_val = ref_max;
                        dst_idx = ((oy * exp_w) + ox) * ch + c;
                        if (!dst_written[dst_idx] || (dst_mem[dst_idx] !== exp_val))
                            mismatches++;
                    end
                end
            end

            if (mismatches != 0)
                $display("[ERR] %s mismatches=%0d", id_label, mismatches);
            check({id_label, " HWC numerical match"}, mismatches == 0);
        end
    endtask

    task automatic run_pool_expect_error(
        input string       id_label,
        input int unsigned h_in,
        input int unsigned w_in,
        input int unsigned ch,
        input int unsigned ptype,
        input int unsigned ph,
        input int unsigned pw,
        input int unsigned stride
    );
        int cyc = 0;
        done_pulses = 0;
        err_pulses  = 0;

        @(negedge clk);
        in_h           = h_in;
        in_w           = w_in;
        channels       = ch;
        pool_type      = ptype;
        pool_h         = ph;
        pool_w         = pw;
        pool_stride    = stride;
        out_h_override = 0;
        out_w_override = 0;
        start          = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;

        while ((done_pulses == 0) && (err_pulses == 0) && (cyc < 1000)) begin
            @(posedge clk);
            cyc++;
        end

        check({id_label, " asserts error pulse"}, (err_pulses == 1) && (done_pulses == 0));
    endtask

    initial begin
        rst            = 1'b1;
        start          = 1'b0;
        in_h           = 0;
        in_w           = 0;
        channels       = 0;
        pool_type      = 0;
        pool_h         = 0;
        pool_w         = 0;
        pool_stride    = 0;
        out_h_override = 0;
        out_w_override = 0;
        clear_memories_and_faults();

        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // POL01: Basic 2x2 pooling (1 channel, 2x2)
        clear_memories_and_faults();
        src_mem[0] = 16'sd3;  src_mem[1] = 16'sd9;
        src_mem[2] = 16'sd5;  src_mem[3] = 16'sd2;
        run_pool_expect_pass("POL01_BASIC_2x2", 2, 2, 1, 1, 2, 2, 2);

        // POL02: All-negative window
        clear_memories_and_faults();
        src_mem[0] = -16'sd40; src_mem[1] = -16'sd5;
        src_mem[2] = -16'sd12; src_mem[3] = -16'sd99;
        run_pool_expect_pass("POL02_ALL_NEG", 2, 2, 1, 1, 2, 2, 2);

        // POL03: Mixed positive/negative window
        clear_memories_and_faults();
        src_mem[0] = -16'sd4;  src_mem[1] = 16'sd2;
        src_mem[2] = -16'sd1;  src_mem[3] = 16'sd0;
        run_pool_expect_pass("POL03_MIXED", 2, 2, 1, 1, 2, 2, 2);

        // POL04 & POL05: Multiple channels + multiple HWC output positions
        clear_memories_and_faults();
        for (int i = 0; i < 4 * 4 * 4; i++)
            src_mem[i] = DATA_BITS'($signed((i * 13) % 97) - 40);
        run_pool_expect_pass("POL04_POL05_MULTI_CH_HWC", 4, 4, 4, 1, 2, 2, 2, 2, 2);

        // POL09, POL10, POL11, POL17: Backpressure & write-stall stability
        clear_memories_and_faults();
        for (int i = 0; i < 4 * 4 * 2; i++)
            src_mem[i] = DATA_BITS'($signed((i * 7) % 50) - 10);
        stall_wr_cycles_remaining = 6;
        run_pool_expect_pass("POL09_10_11_17_STALL_WR", 4, 4, 2, 1, 2, 2, 2, 2, 2);
        check("POL11 Write backpressure observed", wr_stall_count > 0);

        // POL12: Read error handling
        clear_memories_and_faults();
        src_mem[0] = 16'sd1;
        inject_rd_err_on_addr = 1'b1;
        inject_rd_err_addr    = 0;
        run_pool_expect_error("POL12_RD_ERR", 2, 2, 1, 1, 2, 2, 2);

        // POL13: Write error handling
        clear_memories_and_faults();
        src_mem[0] = 16'sd1;
        inject_wr_err_on_addr = 1'b1;
        inject_wr_err_addr    = 0;
        run_pool_expect_error("POL13_WR_ERR", 2, 2, 1, 1, 2, 2, 2);

        // POL14: Invalid dimensions
        run_pool_expect_error("POL14_ZERO_DIM", 0, 4, 2, 1, 2, 2, 2);
        run_pool_expect_error("POL14_ZERO_STRIDE", 4, 4, 2, 1, 2, 2, 0);

        // POL15: Unsupported pool type
        run_pool_expect_error("POL15_BAD_TYPE", 4, 4, 2, 99, 2, 2, 2);

        // POL16: Reset during pooling
        clear_memories_and_faults();
        for (int i = 0; i < 64; i++) src_mem[i] = 16'sd11;
        @(negedge clk);
        in_h = 4; in_w = 4; channels = 4; pool_type = 1;
        pool_h = 2; pool_w = 2; pool_stride = 2;
        start = 1'b1;
        @(posedge clk);
        #1;
        start = 1'b0;
        repeat (5) @(posedge clk);
        @(negedge clk);
        rst = 1'b1;
        @(posedge clk);
        #1;
        check("POL16 Reset clears busy", !busy && !error && !done);
        @(negedge clk);
        rst = 1'b0;

        // POL06: Full 32x32x16 -> 16x16x16 (16,384 elements)
        clear_memories_and_faults();
        for (int i = 0; i < MEM_DEPTH; i++)
            src_mem[i] = DATA_BITS'($signed((i * 19) % 128) - 32);
        run_pool_expect_pass("POL06_32x32x16", 32, 32, 16, 1, 2, 2, 2, 16, 16);

        // POL07: Full 16x16x32 -> 8x8x32 (8,192 elements)
        clear_memories_and_faults();
        for (int i = 0; i < 16 * 16 * 32; i++)
            src_mem[i] = DATA_BITS'($signed((i * 23) % 128) - 48);
        run_pool_expect_pass("POL07_16x16x32", 16, 16, 32, 1, 2, 2, 2, 8, 8);

        // POL08: Full 8x8x64 -> 4x4x64 (4,096 elements)
        clear_memories_and_faults();
        for (int i = 0; i < 8 * 8 * 64; i++)
            src_mem[i] = DATA_BITS'($signed((i * 29) % 128) - 64);
        run_pool_expect_pass("POL08_8x8x64", 8, 8, 64, 1, 2, 2, 2, 4, 4);

        $display("\n======================================");
        $display("POOLING TB SUMMARY: PASS=%0d FAIL=%0d", pass_count, fail_count);
        $display("======================================");

        if (fail_count != 0)
            $fatal(1, "POOLING TB FAILED");

        $finish;
    end

endmodule
