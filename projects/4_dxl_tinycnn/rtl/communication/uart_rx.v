module uart_rx #(
    parameter integer CLKS_PER_BIT = 104
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       rx_serial,
    output reg [7:0]  rx_data,
    output reg        rx_valid
);

    localparam [1:0] IDLE  = 2'd0;
    localparam [1:0] START = 2'd1;
    localparam [1:0] DATA  = 2'd2;
    localparam [1:0] STOP  = 2'd3;

    localparam integer HALF_BIT = CLKS_PER_BIT / 2;

    reg [1:0]  state;
    reg [15:0] clock_count;
    reg [2:0]  bit_index;

    reg rx_meta;
    reg rx_sync;

    initial begin
        state       = IDLE;
        clock_count = 16'd0;
        bit_index   = 3'd0;
        rx_data     = 8'h00;
        rx_valid    = 1'b0;

        rx_meta     = 1'b1;
        rx_sync     = 1'b1;
    end

    always @(posedge clk) begin
        // Keep the 2-FF synchronizer on the idle-high line level.
        rx_meta <= rx_serial;
        rx_sync <= rx_meta;

        if (rst) begin
            state       <= IDLE;
            clock_count <= 16'd0;
            bit_index   <= 3'd0;
            rx_data     <= 8'h00;
            rx_valid    <= 1'b0;
            rx_meta     <= 1'b1;
            rx_sync     <= 1'b1;
        end else begin
            rx_valid <= 1'b0;

            case (state)
                IDLE: begin
                    clock_count <= 16'd0;

                    if (rx_sync == 1'b0) begin
                        clock_count <= HALF_BIT - 1;
                        state       <= START;
                    end
                end

                START: begin
                    if (clock_count == 16'd0) begin
                        if (rx_sync == 1'b0) begin
                            clock_count <= CLKS_PER_BIT - 1;
                            bit_index   <= 3'd0;
                            state       <= DATA;
                        end else begin
                            state <= IDLE;
                        end
                    end else begin
                        clock_count <= clock_count - 16'd1;
                    end
                end

                DATA: begin
                    if (clock_count == 16'd0) begin
                        rx_data[bit_index] <= rx_sync;
                        clock_count        <= CLKS_PER_BIT - 1;

                        if (bit_index == 3'd7) begin
                            state <= STOP;
                        end else begin
                            bit_index <= bit_index + 3'd1;
                        end
                    end else begin
                        clock_count <= clock_count - 16'd1;
                    end
                end

                STOP: begin
                    if (clock_count == 16'd0) begin
                        if (rx_sync == 1'b1) begin
                            rx_valid <= 1'b1;
                        end

                        state <= IDLE;
                    end else begin
                        clock_count <= clock_count - 16'd1;
                    end
                end

                default: begin
                    state       <= IDLE;
                    clock_count <= 16'd0;
                end
            endcase
        end
    end

endmodule
