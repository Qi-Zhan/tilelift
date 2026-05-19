// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK: T.annotate_layout({
// CHECK-SAME: TL.Fragment([256], forward_fn=lambda q: (q % 128, q // 128))
// CHECK-SAME: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=128)
// CHECK: T.reduce_sum(
// CHECK-SAME: dim=0

module {
  func.func @reduce_1d() {
    affine.parallel (%block) = (0) to (1) {
      func.call @reduce_1d_block() : () -> ()
    }
    return
  }

  func.func @reduce_1d_block() attributes {tile.extracted_block, tile.source_func = @reduce_1d} {
    %cst = arith.constant 1.000000e+00 : f32
    %src = tt.splat %cst : f32 -> tensor<256xf32>
    %reduced = tt.reduce %src axis = 0 {
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    } : (tensor<256xf32>) -> f32
    return
  }
}
