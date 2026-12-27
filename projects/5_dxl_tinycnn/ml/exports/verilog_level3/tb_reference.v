`timescale 1ns/1ps
// Behavioural reference model (simulation only, not synthesisable).
// Run inside this folder:  iverilog -o tb tb_reference.v && vvp tb
module tb_reference;
  parameter N_IMAGES = 2;   // 1 .. 20
  reg signed [7:0]  w_conv1 [0:863];
  reg signed [31:0] b_conv1 [0:31];
  reg signed [15:0] g_conv1 [0:32767];
  reg signed [7:0]  w_conv2 [0:9215];
  reg signed [31:0] b_conv2 [0:31];
  reg signed [15:0] g_conv2 [0:8191];
  reg signed [7:0]  w_conv3 [0:18431];
  reg signed [31:0] b_conv3 [0:63];
  reg signed [15:0] g_conv3 [0:16383];
  reg signed [7:0]  w_conv4 [0:36863];
  reg signed [31:0] b_conv4 [0:63];
  reg signed [15:0] g_conv4 [0:4095];
  reg signed [7:0]  w_conv5 [0:36863];
  reg signed [31:0] b_conv5 [0:63];
  reg signed [15:0] g_conv5 [0:1023];
  reg signed [7:0]  w_classifier [0:4095];
  reg signed [31:0] b_classifier [0:3];
  reg signed [31:0] g_classifier [0:3];
  reg [7:0]         images [0:61439];
  reg signed [31:0] expected [0:79];
  integer x [0:32767];
  integer y [0:32767];
  integer img, r, c, o, k, kr, kc, iy, ix, best, errors;
  reg signed [63:0] acc;

  function signed [63:0] sat32(input signed [63:0] a);
    if (a > 64'sd2147483647) sat32 = 64'sd2147483647;
    else if (a < -64'sd2147483648) sat32 = -64'sd2147483648;
    else sat32 = a;
  endfunction

  function signed [63:0] requant(input signed [63:0] a);
    reg signed [63:0] v;
    begin
      v = (a + 64'sd64) >>> 7;
      if (v > 64'sd32767) requant = 64'sd32767;
      else if (v < -64'sd32768) requant = -64'sd32768;
      else requant = v;
    end
  endfunction

  initial begin
    $readmemh("conv1_weight.hex", w_conv1);
    $readmemh("conv1_bias.hex", b_conv1);
    $readmemh("golden_conv1.hex", g_conv1);
    $readmemh("conv2_weight.hex", w_conv2);
    $readmemh("conv2_bias.hex", b_conv2);
    $readmemh("golden_conv2.hex", g_conv2);
    $readmemh("conv3_weight.hex", w_conv3);
    $readmemh("conv3_bias.hex", b_conv3);
    $readmemh("golden_conv3.hex", g_conv3);
    $readmemh("conv4_weight.hex", w_conv4);
    $readmemh("conv4_bias.hex", b_conv4);
    $readmemh("golden_conv4.hex", g_conv4);
    $readmemh("conv5_weight.hex", w_conv5);
    $readmemh("conv5_bias.hex", b_conv5);
    $readmemh("golden_conv5.hex", g_conv5);
    $readmemh("classifier_weight.hex", w_classifier);
    $readmemh("classifier_bias.hex", b_classifier);
    $readmemh("golden_classifier.hex", g_classifier);
    $readmemh("test_images.hex", images);
    $readmemh("expected_logits.hex", expected);
    errors = 0;
    for (img = 0; img < N_IMAGES; img = img + 1) begin
      for (k = 0; k < 3072; k = k + 1) x[k] = images[img*3072 + k];

      // conv1: conv 32x32x3 -> 32x32x32
      for (r = 0; r < 32; r = r + 1)
        for (c = 0; c < 32; c = c + 1)
          for (o = 0; o < 32; o = o + 1) begin
            acc = b_conv1[o];
            for (kr = 0; kr < 3; kr = kr + 1)
              for (kc = 0; kc < 3; kc = kc + 1) begin
                iy = r*1 + kr - 1;
                ix = c*1 + kc - 1;
                if (iy >= 0 && iy < 32 && ix >= 0 && ix < 32)
                  for (k = 0; k < 3; k = k + 1)
                    acc = acc + x[(iy*32 + ix)*3 + k] * w_conv1[((o*3 + kr)*3 + kc)*3 + k];
              end
            acc = sat32(acc); acc = requant(acc); if (acc < 0) acc = 0;
            y[(r*32 + c)*32 + o] = acc;
          end
      for (k = 0; k < 32768; k = k + 1) x[k] = y[k];
      if (img == 0)
        for (k = 0; k < 32768; k = k + 1)
          if (x[k] !== g_conv1[k]) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH conv1 index %0d: got %0d expected %0d", k, x[k], g_conv1[k]);
          end

      // conv2: conv 32x32x32 -> 32x32x32
      for (r = 0; r < 32; r = r + 1)
        for (c = 0; c < 32; c = c + 1)
          for (o = 0; o < 32; o = o + 1) begin
            acc = b_conv2[o];
            for (kr = 0; kr < 3; kr = kr + 1)
              for (kc = 0; kc < 3; kc = kc + 1) begin
                iy = r*1 + kr - 1;
                ix = c*1 + kc - 1;
                if (iy >= 0 && iy < 32 && ix >= 0 && ix < 32)
                  for (k = 0; k < 32; k = k + 1)
                    acc = acc + x[(iy*32 + ix)*32 + k] * w_conv2[((o*3 + kr)*3 + kc)*32 + k];
              end
            acc = sat32(acc); acc = requant(acc); if (acc < 0) acc = 0;
            y[(r*32 + c)*32 + o] = acc;
          end
      // conv2: max pool -> 16x16x32
      for (r = 0; r < 16; r = r + 1)
        for (c = 0; c < 16; c = c + 1)
          for (o = 0; o < 32; o = o + 1) begin
            best = y[((r*2)*32 + c*2)*32 + o];
            for (kr = 0; kr < 2; kr = kr + 1)
              for (kc = 0; kc < 2; kc = kc + 1)
                if (y[((r*2 + kr)*32 + c*2 + kc)*32 + o] > best)
                  best = y[((r*2 + kr)*32 + c*2 + kc)*32 + o];
            x[(r*16 + c)*32 + o] = best;
          end
      if (img == 0)
        for (k = 0; k < 8192; k = k + 1)
          if (x[k] !== g_conv2[k]) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH conv2 index %0d: got %0d expected %0d", k, x[k], g_conv2[k]);
          end

      // conv3: conv 16x16x32 -> 16x16x64
      for (r = 0; r < 16; r = r + 1)
        for (c = 0; c < 16; c = c + 1)
          for (o = 0; o < 64; o = o + 1) begin
            acc = b_conv3[o];
            for (kr = 0; kr < 3; kr = kr + 1)
              for (kc = 0; kc < 3; kc = kc + 1) begin
                iy = r*1 + kr - 1;
                ix = c*1 + kc - 1;
                if (iy >= 0 && iy < 16 && ix >= 0 && ix < 16)
                  for (k = 0; k < 32; k = k + 1)
                    acc = acc + x[(iy*16 + ix)*32 + k] * w_conv3[((o*3 + kr)*3 + kc)*32 + k];
              end
            acc = sat32(acc); acc = requant(acc); if (acc < 0) acc = 0;
            y[(r*16 + c)*64 + o] = acc;
          end
      for (k = 0; k < 16384; k = k + 1) x[k] = y[k];
      if (img == 0)
        for (k = 0; k < 16384; k = k + 1)
          if (x[k] !== g_conv3[k]) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH conv3 index %0d: got %0d expected %0d", k, x[k], g_conv3[k]);
          end

      // conv4: conv 16x16x64 -> 16x16x64
      for (r = 0; r < 16; r = r + 1)
        for (c = 0; c < 16; c = c + 1)
          for (o = 0; o < 64; o = o + 1) begin
            acc = b_conv4[o];
            for (kr = 0; kr < 3; kr = kr + 1)
              for (kc = 0; kc < 3; kc = kc + 1) begin
                iy = r*1 + kr - 1;
                ix = c*1 + kc - 1;
                if (iy >= 0 && iy < 16 && ix >= 0 && ix < 16)
                  for (k = 0; k < 64; k = k + 1)
                    acc = acc + x[(iy*16 + ix)*64 + k] * w_conv4[((o*3 + kr)*3 + kc)*64 + k];
              end
            acc = sat32(acc); acc = requant(acc); if (acc < 0) acc = 0;
            y[(r*16 + c)*64 + o] = acc;
          end
      // conv4: max pool -> 8x8x64
      for (r = 0; r < 8; r = r + 1)
        for (c = 0; c < 8; c = c + 1)
          for (o = 0; o < 64; o = o + 1) begin
            best = y[((r*2)*16 + c*2)*64 + o];
            for (kr = 0; kr < 2; kr = kr + 1)
              for (kc = 0; kc < 2; kc = kc + 1)
                if (y[((r*2 + kr)*16 + c*2 + kc)*64 + o] > best)
                  best = y[((r*2 + kr)*16 + c*2 + kc)*64 + o];
            x[(r*8 + c)*64 + o] = best;
          end
      if (img == 0)
        for (k = 0; k < 4096; k = k + 1)
          if (x[k] !== g_conv4[k]) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH conv4 index %0d: got %0d expected %0d", k, x[k], g_conv4[k]);
          end

      // conv5: conv 8x8x64 -> 8x8x64
      for (r = 0; r < 8; r = r + 1)
        for (c = 0; c < 8; c = c + 1)
          for (o = 0; o < 64; o = o + 1) begin
            acc = b_conv5[o];
            for (kr = 0; kr < 3; kr = kr + 1)
              for (kc = 0; kc < 3; kc = kc + 1) begin
                iy = r*1 + kr - 1;
                ix = c*1 + kc - 1;
                if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8)
                  for (k = 0; k < 64; k = k + 1)
                    acc = acc + x[(iy*8 + ix)*64 + k] * w_conv5[((o*3 + kr)*3 + kc)*64 + k];
              end
            acc = sat32(acc); acc = requant(acc); if (acc < 0) acc = 0;
            y[(r*8 + c)*64 + o] = acc;
          end
      // conv5: max pool -> 4x4x64
      for (r = 0; r < 4; r = r + 1)
        for (c = 0; c < 4; c = c + 1)
          for (o = 0; o < 64; o = o + 1) begin
            best = y[((r*2)*8 + c*2)*64 + o];
            for (kr = 0; kr < 2; kr = kr + 1)
              for (kc = 0; kc < 2; kc = kc + 1)
                if (y[((r*2 + kr)*8 + c*2 + kc)*64 + o] > best)
                  best = y[((r*2 + kr)*8 + c*2 + kc)*64 + o];
            x[(r*4 + c)*64 + o] = best;
          end
      if (img == 0)
        for (k = 0; k < 1024; k = k + 1)
          if (x[k] !== g_conv5[k]) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH conv5 index %0d: got %0d expected %0d", k, x[k], g_conv5[k]);
          end

      // classifier: fully connected 1024 -> 4
      for (o = 0; o < 4; o = o + 1) begin
        acc = b_classifier[o];
        for (k = 0; k < 1024; k = k + 1) acc = acc + x[k] * w_classifier[o*1024 + k];
        acc = sat32(acc);
        y[o] = acc;
      end
      for (k = 0; k < 4; k = k + 1) x[k] = y[k];
      if (img == 0)
        for (k = 0; k < 4; k = k + 1)
          if (x[k] !== g_classifier[k]) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH classifier index %0d: got %0d expected %0d", k, x[k], g_classifier[k]);
          end
      best = 0;
      for (k = 0; k < 4; k = k + 1) begin
        if (x[k] !== expected[img*4 + k]) errors = errors + 1;
        if (x[k] > x[best]) best = k;
      end
      $display("image %0d: class %0d", img, best);
    end
    if (errors == 0) $display("PASS: Verilog matches Python");
    else $display("FAIL: %0d mismatches", errors);
    $finish;
  end
endmodule
