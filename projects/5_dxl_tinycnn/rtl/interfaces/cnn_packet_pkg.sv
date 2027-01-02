`timescale 1ns/1ps
`include "dxl_tinycnn_config.vh"

package cnn_packet_pkg;

    // Framing & wire-order constants (AA 55 on UART)
    localparam byte SYNC_BYTE_0              = 8'hAA;
    localparam byte SYNC_BYTE_1              = 8'h55;
    localparam int  SYNC_BYTES               = 2;
    localparam int  HEADER_NON_SYNC_BYTES    = 4; // TYPE (1) + SEQ (1) + LEN (2 LE)
    localparam int  CRC_BYTES                = 2; // CRC-16/CCITT-FALSE LE

    // Packet types (matches config/dxl_tinycnn.json)
    localparam byte PKT_TYPE_IMAGE           = 8'h01; // Host -> FPGA (3072B RGB HWC)
    localparam byte PKT_TYPE_INFERENCE       = 8'h02; // Host -> FPGA (0B initial)
    localparam byte PKT_TYPE_RESULT          = 8'h03; // FPGA -> Host (21B LE)
    localparam byte PKT_TYPE_STATUS          = 8'h04; // FPGA -> Host
    localparam byte PKT_TYPE_ERROR           = 8'h05; // FPGA -> Host (4B: code, type, detail LE)

    // Payload sizes
    localparam int  MAX_IMAGE_PAYLOAD_BYTES  = 3072; // 32 x 32 x 3
    localparam int  MAX_PACKET_PAYLOAD_BYTES = MAX_IMAGE_PAYLOAD_BYTES;
    localparam int  RESULT_PAYLOAD_BYTES     = 21;   // 1B class + 4*4B INT32 LE + 4B cycles LE
    localparam int  ERROR_PAYLOAD_BYTES      = 4;    // 1B code + 1B offending type + 2B detail LE
    localparam int  NUM_RESULT_CLASSES       = `CNN_NUM_CLASSES;

    // CRC-16/CCITT-FALSE (over TYPE, SEQ, LEN_LO, LEN_HI, PAYLOAD)
    localparam logic [15:0] CRC16_POLY       = 16'h1021;
    localparam logic [15:0] CRC16_INIT       = 16'hFFFF;
    localparam logic [15:0] CRC16_XOR_OUT    = 16'h0000;
    localparam logic [15:0] CRC16_CHECK_123456789 = 16'h29B1;

    // Error codes (echo offending SEQ on ERROR packet)
    localparam byte ERR_INVALID_SYNC         = 8'h01;
    localparam byte ERR_UNSUPPORTED_TYPE     = 8'h02;
    localparam byte ERR_INVALID_LENGTH       = 8'h03;
    localparam byte ERR_CRC_MISMATCH         = 8'h04;
    localparam byte ERR_NO_VALID_IMAGE       = 8'h05;
    localparam byte ERR_BUSY                 = 8'h06;
    localparam byte ERR_INCOMPLETE_PACKET    = 8'h07;
    localparam byte ERR_UART_TRANSPORT       = 8'h08;

    typedef enum logic [3:0] {
        PKT_RX_IDLE          = 4'd0,
        PKT_RX_SYNC_1        = 4'd1,
        PKT_RX_TYPE          = 4'd2,
        PKT_RX_SEQ           = 4'd3,
        PKT_RX_LEN_LO        = 4'd4,
        PKT_RX_LEN_HI        = 4'd5,
        PKT_RX_PAYLOAD       = 4'd6,
        PKT_RX_CRC_LO        = 4'd7,
        PKT_RX_CRC_HI        = 4'd8,
        PKT_RX_VALIDATE      = 4'd9,
        PKT_RX_ERROR_RECOVER = 4'd10
    } pkt_rx_state_t;

    typedef enum logic [3:0] {
        PKT_TX_IDLE          = 4'd0,
        PKT_TX_SYNC_0        = 4'd1,
        PKT_TX_SYNC_1        = 4'd2,
        PKT_TX_TYPE          = 4'd3,
        PKT_TX_SEQ           = 4'd4,
        PKT_TX_LEN_LO        = 4'd5,
        PKT_TX_LEN_HI        = 4'd6,
        PKT_TX_PAYLOAD       = 4'd7,
        PKT_TX_CRC_LO        = 4'd8,
        PKT_TX_CRC_HI        = 4'd9,
        PKT_TX_DONE          = 4'd10
    } pkt_tx_state_t;

    function automatic logic [15:0] crc16_ccitt_false_byte(
        input logic [15:0] crc_in,
        input logic [7:0]  data_byte
    );
        logic [15:0] crc_work;
        crc_work = crc_in ^ {data_byte, 8'h00};
        for (int b = 0; b < 8; b++) begin
            if (crc_work[15])
                crc_work = (crc_work << 1) ^ CRC16_POLY;
            else
                crc_work = crc_work << 1;
        end
        return crc_work ^ CRC16_XOR_OUT;
    endfunction

endpackage
