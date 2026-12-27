// AUTO-GENERATED FILE. DO NOT EDIT.
// Source: config/dxl_tinycnn.json
// SHA256: dd7b0746d1b923e8e7686e305b70f33579da5c7940fb3fe4fdc2436e670e4e9b
`include "dxl_tinycnn_config.vh"

package dxl_tinycnn_config_pkg;
  localparam int unsigned CNN_NUM_LAYERS = `CNN_NUM_LAYERS;
  typedef struct packed {
    int unsigned layer_type;
    int unsigned activation;
    int unsigned pool_type;
    int unsigned use_bias;
    int unsigned in_h;
    int unsigned in_w;
    int unsigned in_ch;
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

  localparam cnn_layer_cfg_t CNN_LAYERS [0:CNN_NUM_LAYERS-1] = '{
    '{1, 1, 1, 1, 64, 64, 1, 32, 32, 4, 3, 3, 1, 1, 2, 2, 2, 0, 0, 36, 4, 40, 147456},
    '{1, 1, 1, 1, 32, 32, 4, 16, 16, 8, 3, 3, 1, 1, 2, 2, 2, 0, 0, 288, 8, 296, 294912},
    '{2, 0, 0, 1, 16, 16, 8, 1, 1, 4, 1, 1, 1, 1, 0, 0, 0, 2048, 4, 8192, 4, 8196, 8192}
  };

  localparam int unsigned CNN_LAYER_PARAM_CNT [0:CNN_NUM_LAYERS-1] = '{40, 296, 8196};
  localparam string CNN_LAYER_NAMES [0:CNN_NUM_LAYERS-1] = '{"conv1", "conv2", "classifier"};

endpackage
