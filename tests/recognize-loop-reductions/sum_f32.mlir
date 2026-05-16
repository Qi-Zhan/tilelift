// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-recognize-loop-reductions)' | %FileCheck %s --implicit-check-not=affine.for

// CHECK-LABEL: func.func @sum_f32
// CHECK: tt.load {{.*}} : tensor<4x8x!tt.ptr<f32>> -> tensor<4x8xf32>
// CHECK: tt.reduce {{.*}} axis = 1 {
// CHECK: arith.addf {{.*}} : f32
// CHECK: tt.reduce.return {{.*}} : f32
func.func @sum_f32(%in: !tt.ptr<f32>) -> tensor<4xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %idx = tt.make_range 0 to 4 : tensor<4xindex>
  %zero = tt.splat %cst : f32 -> tensor<4xf32>
  %sum = affine.for %i = 0 to 8 iter_args(%acc = %zero) -> tensor<4xf32> {
    %s = tt.splat %i : index -> tensor<4xindex>
    %c4 = arith.constant 4 : index
    %c4s = tt.splat %c4 : index -> tensor<4xindex>
    %row = arith.muli %s, %c4s : tensor<4xindex>
    %off = arith.addi %row, %idx : tensor<4xindex>
    %ptr = tt.addptr %in, %off : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %next = arith.addf %acc, %v : tensor<4xf32>
    affine.yield %next : tensor<4xf32>
  }
  return %sum : tensor<4xf32>
}
