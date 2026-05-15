// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK: T.annotate_layout({
// CHECK-SAME: TL.Fragment([32, 4], forward_fn=lambda p, q: (q * 4 + p % 4, p // 4))
// CHECK-SAME: TL.Fragment([4], forward_fn=lambda q, rep: (q * 4 + rep, 0), replicate=4)
// CHECK: T.reduce_sum(
// CHECK-SAME: dim=0

module {
  func.func @reduce_axis0() {
    affine.parallel (%block) = (0) to (1) {
      func.call @reduce_axis0_block() : () -> ()
    }
    return
  }

  func.func @reduce_axis0_block() attributes {tile.extracted_block, tile.source_func = @reduce_axis0} {
    %cst = arith.constant 1.000000e+00 : f32
    %src = tt.splat %cst : f32 -> tensor<32x4xf32>
    %reduced = tt.reduce %src axis = 0 {
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    } : (tensor<32x4xf32>) -> tensor<4xf32>
    return
  }
}
