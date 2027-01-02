
`timescale 1ns/1ps

module crc16_ccitt #(
    parameter logic [15:0] POLY     = 16'h1021,
    parameter logic [15:0] INIT_VAL = 16'hFFFF,
    parameter logic [15:0] XOR_OUT  = 16'h0000
) (
    input  logic        clk,
    input  logic        rst,
    input  logic        init,
    input  logic        data_valid,
    input  logic [7:0]  data_in,
    output logic [15:0] crc_out
);

    logic [15:0] crc_reg;
    logic [15:0] crc_next;
    logic [15:0] work;

    always_comb begin
        work = crc_reg ^ {data_in, 8'h00};
        for (int i = 0; i < 8; i++) begin
            if (work[15])
                work = (work << 1) ^ POLY;
            else
                work = work << 1;
        end
        crc_next = work ^ XOR_OUT;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            crc_reg <= INIT_VAL;
        end else if (init) begin
            crc_reg <= INIT_VAL;
        end else if (data_valid) begin
            crc_reg <= crc_next;
        end
    end

    assign crc_out = crc_reg ^ XOR_OUT;

endmodule
