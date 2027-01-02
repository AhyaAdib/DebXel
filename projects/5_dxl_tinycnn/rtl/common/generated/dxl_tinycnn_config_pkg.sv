// AUTO-GENERATED FILE. DO NOT EDIT.
// Source: config/dxl_tinycnn.json
// SHA256: 870bc26eafb002ded30e5b9bb8b8242a9983723a440604d5a76c81b66b874682

`include "dxl_tinycnn_config.vh"

package dxl_tinycnn_config_pkg;

  localparam int unsigned CNN_LAYER_COUNT = `CNN_NUM_LAYERS;

  typedef struct packed {
    int unsigned layer_type;
    int unsigned activation;
    int unsigned pool_type;
    int unsigned use_bias;
    int unsigned in_h;
    int unsigned in_w;
    int unsigned in_ch;
    int unsigned conv_h;
    int unsigned conv_w;
    int unsigned out_h;
    int unsigned out_w;
    int unsigned out_ch;
    int unsigned kernel_h;
    int unsigned kernel_w;
    int unsigned stride;
    int unsigned padding;
    int unsigned pool_h;
    int unsigned pool_w;
    int unsigned pool_stride;
    int unsigned in_features;
    int unsigned out_features;
    int unsigned weight_count;
    int unsigned bias_count;
    int unsigned param_cnt;
    int unsigned mac_count;
  } cnn_layer_cfg_t;

  localparam cnn_layer_cfg_t CNN_LAYERS [0:CNN_LAYER_COUNT-1] = '{
    '{1, 1, 0, 1, 32, 32, 3, 32, 32, 32, 32, 16, 3, 3, 1, 1, 1, 1, 1, 0, 0, 432, 16, 448, 442368},
    '{1, 1, 1, 1, 32, 32, 16, 32, 32, 16, 16, 16, 3, 3, 1, 1, 2, 2, 2, 0, 0, 2304, 16, 2320, 2359296},
    '{1, 1, 0, 1, 16, 16, 16, 16, 16, 16, 16, 32, 3, 3, 1, 1, 1, 1, 1, 0, 0, 4608, 32, 4640, 1179648},
    '{1, 1, 1, 1, 16, 16, 32, 16, 16, 8, 8, 32, 3, 3, 1, 1, 2, 2, 2, 0, 0, 9216, 32, 9248, 2359296},
    '{1, 1, 0, 1, 8, 8, 32, 8, 8, 8, 8, 64, 3, 3, 1, 1, 1, 1, 1, 0, 0, 18432, 64, 18496, 1179648},
    '{1, 1, 1, 1, 8, 8, 64, 8, 8, 4, 4, 64, 3, 3, 1, 1, 2, 2, 2, 0, 0, 36864, 64, 36928, 2359296},
    '{2, 0, 0, 1, 4, 4, 64, 4, 4, 1, 1, 4, 1, 1, 1, 0, 1, 1, 1, 1024, 4, 4096, 4, 4100, 4096}
  };

  localparam int unsigned CNN_LAYER_PARAM_CNT [0:CNN_LAYER_COUNT-1] = '{448, 2320, 4640, 9248, 18496, 36928, 4100};
  localparam int unsigned CNN_LAYER_WEIGHT_CNT [0:CNN_LAYER_COUNT-1] = '{432, 2304, 4608, 9216, 18432, 36864, 4096};
  localparam int unsigned CNN_LAYER_BIAS_CNT [0:CNN_LAYER_COUNT-1] = '{16, 16, 32, 32, 64, 64, 4};
  localparam string CNN_LAYER_NAMES [0:CNN_LAYER_COUNT-1] = '{"conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "classifier"};

  function automatic cnn_layer_cfg_t get_layer_cfg(input int unsigned idx);
    case (idx)
      0: return CNN_LAYERS[0];
      1: return CNN_LAYERS[1];
      2: return CNN_LAYERS[2];
      3: return CNN_LAYERS[3];
      4: return CNN_LAYERS[4];
      5: return CNN_LAYERS[5];
      6: return CNN_LAYERS[6];
      default: return '0;
    endcase
  endfunction

  // ---------------- Packet protocol ----------------
  // Frame: SYNC0 SYNC1 TYPE SEQ LEN_LO LEN_HI PAYLOAD CRC_LO CRC_HI
  localparam byte         SYNC_BYTE_0                = `PKT_SYNC_BYTE_0;
  localparam byte         SYNC_BYTE_1                = `PKT_SYNC_BYTE_1;
  localparam int          SYNC_BYTES                 = `PKT_SYNC_BYTES;
  localparam int          HEADER_NON_SYNC_BYTES      = `PKT_HEADER_NON_SYNC_BYTES;
  localparam int          CRC_BYTES                  = `PKT_CRC_BYTES;

  localparam byte         PKT_TYPE_IMAGE             = `PKT_TYPE_IMAGE;
  localparam byte         PKT_TYPE_INFERENCE         = `PKT_TYPE_INFERENCE;
  localparam byte         PKT_TYPE_RESULT            = `PKT_TYPE_RESULT;
  localparam byte         PKT_TYPE_STATUS            = `PKT_TYPE_STATUS;
  localparam byte         PKT_TYPE_ERROR             = `PKT_TYPE_ERROR;

  localparam int          MAX_IMAGE_PAYLOAD_BYTES    = `PKT_MAX_IMAGE_PAYLOAD_BYTES;
  localparam int          MAX_PACKET_PAYLOAD_BYTES   = `PKT_MAX_PAYLOAD_BYTES;
  localparam int          RESULT_PAYLOAD_BYTES       = `PKT_RESULT_PAYLOAD_BYTES;
  localparam int          ERROR_PAYLOAD_BYTES        = `PKT_ERROR_PAYLOAD_BYTES;
  localparam int          NUM_RESULT_CLASSES         = `CNN_NUM_CLASSES;

  localparam logic [15:0] CRC16_POLY                 = `PKT_CRC_POLY;
  localparam logic [15:0] CRC16_INIT                 = `PKT_CRC_INIT;
  localparam logic [15:0] CRC16_XOR_OUT              = `PKT_CRC_XOR_OUT;
  localparam logic [15:0] CRC16_CHECK_123456789      = `PKT_CRC_CHECK_123456789;

  localparam byte         ERR_INVALID_SYNC           = `PKT_ERR_INVALID_SYNC;
  localparam byte         ERR_UNSUPPORTED_TYPE       = `PKT_ERR_UNSUPPORTED_TYPE;
  localparam byte         ERR_INVALID_LENGTH         = `PKT_ERR_INVALID_LENGTH;
  localparam byte         ERR_CRC_MISMATCH           = `PKT_ERR_CRC_MISMATCH;
  localparam byte         ERR_NO_VALID_IMAGE         = `PKT_ERR_NO_VALID_IMAGE;
  localparam byte         ERR_BUSY                   = `PKT_ERR_BUSY;
  localparam byte         ERR_INCOMPLETE_PACKET      = `PKT_ERR_INCOMPLETE_PACKET;
  localparam byte         ERR_UART_TRANSPORT         = `PKT_ERR_UART_TRANSPORT;

  // One-byte CRC update (MSB first), used by testbenches.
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
