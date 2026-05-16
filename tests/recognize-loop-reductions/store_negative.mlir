// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-recognize-loop-reductions)' | %FileCheck %s

// CHECK-LABEL: func.func @store_negative
// CHECK: scf.for
// CHECK: tt.store
// CHECK-NOT: tt.reduce
func.func @store_negative(%in: !tt.ptr<i32>, %out: !tt.ptr<i32>) -> tensor<8xi32> {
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
    tt.store %ptr, %v : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %next = arith.addi %acc, %v : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  return %sum : tensor<8xi32>
}
