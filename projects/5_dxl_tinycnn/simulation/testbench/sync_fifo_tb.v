`timescale 1ns / 1ps

module sync_fifo_tb;

    parameter DATA_WIDTH = 8;
    parameter DEPTH = 4;

    reg clk;
    reg rst;
    reg wr_en;
    reg rd_en;
    reg [DATA_WIDTH-1:0] din;

    wire [DATA_WIDTH-1:0] dout;
    wire full;
    wire empty;

    integer errors;

    sync_fifo #(
        .DATA_WIDTH(DATA_WIDTH),
        .DEPTH(DEPTH)
    ) dut (
        .clk(clk),
        .rst(rst),
        .wr_en(wr_en),
        .din(din),
        .rd_en(rd_en),
        .dout(dout),
        .full(full),
        .empty(empty)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    task write_byte;
        input [7:0] data;
        begin
            @(negedge clk);
            din = data;
            wr_en = 1'b1;

            @(negedge clk);
            wr_en = 1'b0;
        end
    endtask

    task read_and_check;
        input [7:0] expected;
        begin
            @(negedge clk);
            rd_en = 1'b1;

            @(negedge clk);
            rd_en = 1'b0;

            #1;
            if (dout !== expected) begin
                $display(
                    "ERROR: expected %02h, got %02h at time %0t",
                    expected, dout, $time
                );
                errors = errors + 1;
            end else begin
                $display("PASS: read %02h", dout);
            end
        end
    endtask

    initial begin
        rst = 1'b1;
        wr_en = 1'b0;
        rd_en = 1'b0;
        din = 0;
        errors = 0;

        $display("\n===== SYNC FIFO TEST =====");

        repeat (2) @(negedge clk);
        rst = 1'b0;

        @(negedge clk);

        if (!empty) begin
            $display("ERROR: FIFO should be empty after reset");
            errors = errors + 1;
        end else begin
            $display("PASS: initial empty state");
        end

        write_byte(8'h11);
        write_byte(8'h22);
        write_byte(8'h33);
        write_byte(8'h44);

        @(negedge clk);
        if (!full) begin
            $display("ERROR: FIFO should be full");
            errors = errors + 1;
        end else begin
            $display("PASS: full detection");
        end

        write_byte(8'h55);

        read_and_check(8'h11);
        read_and_check(8'h22);
        read_and_check(8'h33);
        read_and_check(8'h44);

        @(negedge clk);
        if (!empty) begin
            $display("ERROR: FIFO should be empty after reads");
            errors = errors + 1;
        end else begin
            $display("PASS: empty detection after reads");
        end

        @(negedge clk);
        rd_en = 1'b1;
        @(negedge clk);
        rd_en = 1'b0;

        if (errors == 0)
            $display("\n===== FIFO TEST PASSED =====");
        else
            $display("\n===== FIFO TEST FAILED: %0d errors =====", errors);

        $finish;
    end

endmodule
