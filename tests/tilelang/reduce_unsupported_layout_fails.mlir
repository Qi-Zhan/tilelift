// RUN: ! %tilelift-opt %s --tile-print-tilelang -o - 2>&1 | %FileCheck %s

// CHECK: error: TileLang reduce layout currently requires a static reduce extent divisible by 4

module {
  func.func @reduce_unsupported_layout_fails() {
    affine.parallel (%block) = (0) to (1) {
      func.call @reduce_unsupported_layout_fails_block() : () -> ()
    }
    return
  }

  func.func @reduce_unsupported_layout_fails_block() attributes {tile.extracted_block, tile.source_func = @reduce_unsupported_layout_fails} {
    %cst = arith.constant 1.000000e+00 : f32
    %src = tt.splat %cst : f32 -> tensor<3xf32>
    %reduced = tt.reduce %src axis = 0 {
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    } : (tensor<3xf32>) -> f32
    return
  }
}
