// AUTO-GENERATED FILE. DO NOT EDIT.
// Source: config/dxl_tinycnn.json
// SHA256: 3815b228afdb2921e27e28c37deed99b4b8c96546a7808f4f878a8781e5758fa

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

endpackage
