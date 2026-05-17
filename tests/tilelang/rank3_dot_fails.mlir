// RUN: ! %tilelift-opt %s --tile-print-tilelang -o - 2>&1 | %FileCheck %s

// CHECK: TileLang printer only supports rank-2 tt.dot

module {
  func.func @rank3_dot_fails() {
    affine.parallel (%block) = (0) to (1) {
      func.call @rank3_dot_fails_block() : () -> ()
    }
    return
  }

  func.func @rank3_dot_fails_block() attributes {tile.extracted_block, tile.source_func = @rank3_dot_fails} {
    %zero = arith.constant 0.000000e+00 : f32
    %a = tt.splat %zero : f32 -> tensor<2x4x16xf32>
    %b = tt.splat %zero : f32 -> tensor<2x16x4xf32>
    %c = tt.splat %zero : f32 -> tensor<2x4x4xf32>
    %d = tt.dot %a, %b, %c : tensor<2x4x16xf32>, tensor<2x16x4xf32>, tensor<2x4x4xf32> -> tensor<2x4x4xf32>
    return
  }
}
