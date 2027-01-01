`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module cnn_feature_buffer
    import dxl_tinycnn_config_pkg::*;
#(
    parameter int unsigned DATA_BITS = `CNN_ACT_BITS,
    parameter int unsigned ADDR_BITS = 16,
    parameter int unsigned BANK_BITS = 1
) (
    input  logic                        clk,
    input  logic                        rst,

    // Synchronous read port (1-cycle response latency)
    input  logic                        rd_en,
    input  logic [BANK_BITS-1:0]        rd_bank,
    input  logic [ADDR_BITS-1:0]        rd_addr,
    output logic signed [DATA_BITS-1:0] rd_data,
    output logic                        rd_valid,
    output logic                        rd_error,

    // Synchronous write port
    input  logic                        wr_en,
    input  logic [BANK_BITS-1:0]        wr_bank,
    input  logic [ADDR_BITS-1:0]        wr_addr,
    input  logic signed [DATA_BITS-1:0] wr_data,
    output logic                        wr_ready,
    output logic                        wr_error
);

    localparam int unsigned BANK_A = 0;
    localparam int unsigned BANK_B = 1;

    function automatic int unsigned derive_capacity();
        int unsigned max_elements;
        int unsigned elements;

        max_elements = `CNN_INPUT_H * `CNN_INPUT_W * `CNN_INPUT_CHANNELS;

        for (int unsigned i = 0; i < CNN_LAYER_COUNT; i++) begin
            if (CNN_LAYERS[i].layer_type == 1) begin
                elements = CNN_LAYERS[i].conv_h *
                           CNN_LAYERS[i].conv_w *
                           CNN_LAYERS[i].out_ch;
                if (elements > max_elements)
                    max_elements = elements;
            end
        end

        return (max_elements > 0) ? max_elements : 1;
    endfunction

    localparam int unsigned FEATURE_CAPACITY = derive_capacity();
    localparam int unsigned DEPTH            = FEATURE_CAPACITY;

    (* ram_style = "block" *)
    logic signed [DATA_BITS-1:0] bank_a [0:DEPTH-1];

    (* ram_style = "block" *)
    logic signed [DATA_BITS-1:0] bank_b [0:DEPTH-1];

    logic rd_addr_valid;
    logic wr_addr_valid;
    logic rd_bank_valid;
    logic wr_bank_valid;
    logic wr_txn_valid;

    always_comb begin
        rd_addr_valid = (int'(rd_addr) < int'(DEPTH));
        wr_addr_valid = (int'(wr_addr) < int'(DEPTH));
        rd_bank_valid = (int'(rd_bank) == BANK_A) || (int'(rd_bank) == BANK_B);
        wr_bank_valid = (int'(wr_bank) == BANK_A) || (int'(wr_bank) == BANK_B);
        wr_ready      = wr_addr_valid && wr_bank_valid;
        wr_txn_valid  = wr_en && wr_ready;
    end

    // Synchronous read: read-first on same-bank, same-address collision.
    always_ff @(posedge clk) begin
        if (rst) begin
            rd_data  <= '0;
            rd_valid <= 1'b0;
            rd_error <= 1'b0;
        end else begin
            rd_valid <= 1'b0;
            rd_error <= 1'b0;

            if (rd_en) begin
                if (rd_addr_valid && rd_bank_valid) begin
                    unique case (int'(rd_bank))
                        BANK_A:  rd_data <= bank_a[rd_addr];
                        BANK_B:  rd_data <= bank_b[rd_addr];
                        default: rd_data <= '0;
                    endcase
                    rd_valid <= 1'b1;
                end else begin
                    rd_error <= 1'b1;
                end
            end
        end
    end

    // Independent synchronous write port (no full-memory reset clear for BRAM inference).
    always_ff @(posedge clk) begin
        if (rst) begin
            wr_error <= 1'b0;
        end else begin
            wr_error <= wr_en && !wr_ready;

            if (wr_txn_valid) begin
                unique case (int'(wr_bank))
                    BANK_A:  bank_a[wr_addr] <= wr_data;
                    BANK_B:  bank_b[wr_addr] <= wr_data;
                    default: ;
                endcase
            end
        end
    end

`ifndef SYNTHESIS
    int unsigned x_wr_warnings = 0;

    always_ff @(posedge clk) begin
        if (!rst && wr_txn_valid && (^wr_data === 1'bx) && (x_wr_warnings < 8)) begin
            x_wr_warnings++;
            $warning("[FEAT_BUF_X_WR] t=%0t bank=%0d addr=%0d wr_data=%h",
                     $time, int'(wr_bank), int'(wr_addr), wr_data);
        end
    end
`endif

    // Elaboration-time sanity checks.
    initial begin
        if (DEPTH == 0)
            $fatal(1, "cnn_feature_buffer: derived DEPTH must be > 0");
        if (ADDR_BITS < $clog2(DEPTH))
            $fatal(1, "cnn_feature_buffer: ADDR_BITS (%0d) too small for DEPTH (%0d)", ADDR_BITS, DEPTH);
        if (BANK_BITS < 1)
            $fatal(1, "cnn_feature_buffer: BANK_BITS must be >= 1");
    end

endmodule
