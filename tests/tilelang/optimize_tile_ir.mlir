// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-optimize-tile-ir)' | %FileCheck %s

// CHECK-LABEL: func.func @optimize_tile_ir
// CHECK: tt.reduce
// CHECK: tt.store

module {
  func.func @optimize_tile_ir(%out: !tt.ptr<f32>) {
    %cst = arith.constant 1.000000e+00 : f32
    %src = tt.splat %cst : f32 -> tensor<32xf32>
    %reduced = tt.reduce %src axis = 0 {
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    } : (tensor<32xf32>) -> f32
    tt.store %out, %reduced : !tt.ptr<f32>, f32
    return
  }
}
