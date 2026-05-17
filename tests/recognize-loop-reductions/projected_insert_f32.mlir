// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-recognize-loop-reductions)' | %FileCheck %s --implicit-check-not=affine.for

// CHECK-LABEL: func.func @projected_insert_f32
// CHECK: tt.reduce {{.*}} axis = 1 {
// CHECK: arith.addf {{.*}} : f32
// CHECK: tt.reduce.return {{.*}} : f32
// CHECK: tt.insert {{.*}} into {{.*}}[
func.func @projected_insert_f32(%in: !tt.ptr<f32>) -> tensor<4x2xf32> {
  %c0_f32 = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %idx = tt.make_range 0 to 4 : tensor<4xindex>
  %zero = tt.splat %c0_f32 : f32 -> tensor<4x2xf32>
  %sum = affine.for %i = 0 to 8 iter_args(%acc = %zero) -> tensor<4x2xf32> {
    %s = tt.splat %i : index -> tensor<4xindex>
    %stride = tt.splat %c4 : index -> tensor<4xindex>
    %row = arith.muli %s, %stride : tensor<4xindex>
    %off = arith.addi %row, %idx : tensor<4xindex>
    %ptr = tt.addptr %in, %off : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %slice = tt.extract %acc[%c0] : tensor<4x2xf32> -> tensor<4xf32>
    %next = arith.addf %slice, %v : tensor<4xf32>
    %res = tt.insert %next into %acc[%c0] : tensor<4xf32>, tensor<4x2xf32> -> tensor<4x2xf32>
    affine.yield %res : tensor<4x2xf32>
  }
  return %sum : tensor<4x2xf32>
}
