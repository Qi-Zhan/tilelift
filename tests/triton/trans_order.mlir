// RUN: %tilelift-opt %s --tile-print-triton -o - | %FileCheck %s

// CHECK: tl.trans({{v[0-9]+}}, 2, 0, 1)

module {
  func.func @trans_order() {
    affine.parallel (%block) = (0) to (1) {
      func.call @trans_order_block() : () -> ()
    }
    return
  }

  func.func @trans_order_block() attributes {tile.extracted_block, tile.source_func = @trans_order} {
    %zero = arith.constant 0.000000e+00 : f32
    %src = tt.splat %zero : f32 -> tensor<4x4x2xf32>
    %dst = tt.trans %src [2, 0, 1] : tensor<4x4x2xf32> -> tensor<2x4x4xf32>
    return
  }
}
