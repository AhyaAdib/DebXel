`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

module conv_output_buffer #(

    parameter integer DATA_BITS =
        `CONVOLUTION_ACCUMULATOR_BITS,

    parameter integer X_BITS =
        (`IMG_WIDTH_INPUT > 1) ?
        $clog2(`IMG_WIDTH_INPUT) : 1,

    parameter integer Y_BITS =
        (`IMG_HEIGHT_INPUT > 1) ?
        $clog2(`IMG_HEIGHT_INPUT) : 1,

    parameter integer OUTPUT_WIDTH =
        ((`IMG_WIDTH_INPUT - `CONVOLUTION_KERNEL_WIDTH)
        / `CONVOLUTION_STRIDE) + 1,

    parameter integer OUTPUT_HEIGHT =
        ((`IMG_HEIGHT_INPUT - `CONVOLUTION_KERNEL_HEIGHT)
        / `CONVOLUTION_STRIDE) + 1,

    parameter integer FIFO_DEPTH =
        OUTPUT_WIDTH * OUTPUT_HEIGHT,

    parameter integer ADDR_BITS =
        (FIFO_DEPTH > 1) ? $clog2(FIFO_DEPTH) : 1,

    parameter integer COUNT_BITS =
        $clog2(FIFO_DEPTH + 1)

)(
    input wire clk,
    input wire rst,

    // Input interface
    input wire in_valid,
    output wire in_ready,

    input wire signed [DATA_BITS-1:0] in_result,
    input wire in_overflow,

    input wire [X_BITS-1:0] in_x,
    input wire [Y_BITS-1:0] in_y,

    // Output interface
    output wire out_valid,
    input wire out_ready,

    output wire signed [DATA_BITS-1:0] out_result,
    output wire out_overflow,

    output wire [X_BITS-1:0] out_x,
    output wire [Y_BITS-1:0] out_y,

    // Status
    output wire full,
    output wire empty
);

    // Packet layout
    localparam integer PACKET_BITS =
        DATA_BITS + 1 + X_BITS + Y_BITS;

    // FIFO memory
    reg [PACKET_BITS-1:0] fifo_mem [0:FIFO_DEPTH-1];

    // FIFO pointers
    reg [ADDR_BITS-1:0] write_ptr;
    reg [ADDR_BITS-1:0] read_ptr;

    // FIFO occupancy
    reg [COUNT_BITS-1:0] fifo_count;

    // Handshake
    wire input_transfer;
    wire output_transfer;

    assign full  = (fifo_count == FIFO_DEPTH);
    assign empty = (fifo_count == 0);

    // Avoid combinational ready/valid loops and same-slot overwrite when full.
    assign in_ready  = !full;
    assign out_valid = !empty;

    assign input_transfer =
        in_valid && in_ready;

    assign output_transfer =
        out_valid && out_ready;

    // Output packet
    assign {
        out_result,
        out_overflow,
        out_x,
        out_y
    } = fifo_mem[read_ptr];

    // Pointer update
    always @(posedge clk) begin
        if (rst) begin
            write_ptr  <= {ADDR_BITS{1'b0}};
            read_ptr   <= {ADDR_BITS{1'b0}};
            fifo_count <= {COUNT_BITS{1'b0}};
        end else begin

            // Write incoming result
            if (input_transfer) begin

                fifo_mem[write_ptr] <= {
                    in_result,
                    in_overflow,
                    in_x,
                    in_y
                };

                if (write_ptr == FIFO_DEPTH - 1)
                    write_ptr <= {ADDR_BITS{1'b0}};
                else
                    write_ptr <= write_ptr + {{(ADDR_BITS-1){1'b0}}, 1'b1};

            end

            // Read accepted result
            if (output_transfer) begin

                if (read_ptr == FIFO_DEPTH - 1)
                    read_ptr <= {ADDR_BITS{1'b0}};
                else
                    read_ptr <= read_ptr + {{(ADDR_BITS-1){1'b0}}, 1'b1};

            end

            // Occupancy update
            case ({input_transfer, output_transfer})

                2'b10:
                    fifo_count <= fifo_count + {{(COUNT_BITS-1){1'b0}}, 1'b1};

                2'b01:
                    fifo_count <= fifo_count - {{(COUNT_BITS-1){1'b0}}, 1'b1};

                default:
                    fifo_count <= fifo_count;

            endcase
        end
    end

endmodule
