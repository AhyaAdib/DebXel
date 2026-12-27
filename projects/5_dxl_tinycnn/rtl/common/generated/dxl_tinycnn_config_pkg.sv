// AUTO-GENERATED FILE. DO NOT EDIT.
// Source: config/dxl_tinycnn.json
// SHA256: 4aa057a5738ebec247f6a640a18e858a232159d635327806198d55d133fd24c7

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
    '{1, 1, 1, 1, 32, 32, 3, 32, 32, 16, 16, 16, 3, 3, 1, 1, 2, 2, 2, 0, 0, 432, 16, 448, 442368},
    '{1, 1, 1, 1, 16, 16, 16, 16, 16, 8, 8, 32, 3, 3, 1, 1, 2, 2, 2, 0, 0, 4608, 32, 4640, 1179648},
    '{1, 1, 1, 1, 8, 8, 32, 8, 8, 4, 4, 32, 3, 3, 1, 1, 2, 2, 2, 0, 0, 9216, 32, 9248, 589824},
    '{1, 1, 1, 1, 4, 4, 32, 4, 4, 2, 2, 64, 3, 3, 1, 1, 2, 2, 2, 0, 0, 18432, 64, 18496, 294912},
    '{2, 0, 0, 1, 2, 2, 64, 2, 2, 1, 1, 4, 1, 1, 1, 0, 1, 1, 1, 256, 4, 1024, 4, 1028, 1024}
  };

  localparam int unsigned CNN_LAYER_PARAM_CNT [0:CNN_LAYER_COUNT-1] = '{448, 4640, 9248, 18496, 1028};
  localparam int unsigned CNN_LAYER_WEIGHT_CNT [0:CNN_LAYER_COUNT-1] = '{432, 4608, 9216, 18432, 1024};
  localparam int unsigned CNN_LAYER_BIAS_CNT [0:CNN_LAYER_COUNT-1] = '{16, 32, 32, 64, 4};
  localparam string CNN_LAYER_NAMES [0:CNN_LAYER_COUNT-1] = '{"conv1", "conv2", "conv3", "conv4", "classifier"};

endpackage
