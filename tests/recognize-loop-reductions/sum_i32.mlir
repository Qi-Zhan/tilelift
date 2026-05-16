// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-recognize-loop-reductions)' | %FileCheck %s --implicit-check-not=scf.for

// CHECK-LABEL: func.func @sum_i32
// CHECK: tt.load {{.*}} : tensor<8x16x!tt.ptr<i32>> -> tensor<8x16xi32>
// CHECK: %[[REDUCE:[0-9]+]] = tt.reduce {{.*}} axis = 1 {
// CHECK: arith.addi {{.*}} : i32
// CHECK: tt.reduce.return {{.*}} : i32
// CHECK: tt.store {{.*}}, %[[REDUCE]]
func.func @sum_i32(%in: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
  %c0_i32 = arith.constant 0 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %idx = tt.make_range 0 to 8 : tensor<8xindex>
  %zero = tt.splat %c0_i32 : i32 -> tensor<8xi32>
  %sum = scf.for %i = %c0 to %c16 step %c1 iter_args(%acc = %zero) -> tensor<8xi32> {
    %s = tt.splat %i : index -> tensor<8xindex>
    %stride = arith.constant 8 : index
    %stride_s = tt.splat %stride : index -> tensor<8xindex>
    %row = arith.muli %s, %stride_s : tensor<8xindex>
    %off = arith.addi %row, %idx : tensor<8xindex>
    %ptr = tt.addptr %in, %off : !tt.ptr<i32>, tensor<8xindex> -> tensor<8x!tt.ptr<i32>>
    %v = tt.load %ptr : tensor<8x!tt.ptr<i32>> -> tensor<8xi32>
    %next = arith.addi %acc, %v : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  %outp = tt.addptr %out, %idx : !tt.ptr<i32>, tensor<8xindex> -> tensor<8x!tt.ptr<i32>>
  tt.store %outp, %sum : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
  return
}
