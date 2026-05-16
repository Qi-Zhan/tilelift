// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-recognize-loop-reductions)' | %FileCheck %s --implicit-check-not=scf.for

// CHECK-LABEL: func.func @max_f32
// CHECK: tt.reduce {{.*}} axis = 1 {
// CHECK: arith.maximumf {{.*}} : f32
// CHECK: tt.reduce.return {{.*}} : f32
func.func @max_f32(%in: !tt.ptr<f32>) -> tensor<4xf32> {
  %cst = arith.constant 0xFF800000 : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %idx = tt.make_range 0 to 4 : tensor<4xindex>
  %init = tt.splat %cst : f32 -> tensor<4xf32>
  %max = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %init) -> tensor<4xf32> {
    %s = tt.splat %i : index -> tensor<4xindex>
    %c4 = arith.constant 4 : index
    %c4s = tt.splat %c4 : index -> tensor<4xindex>
    %row = arith.muli %s, %c4s : tensor<4xindex>
    %off = arith.addi %row, %idx : tensor<4xindex>
    %ptr = tt.addptr %in, %off : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    %v = tt.load %ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %next = arith.maximumf %acc, %v : tensor<4xf32>
    scf.yield %next : tensor<4xf32>
  }
  return %max : tensor<4xf32>
}
