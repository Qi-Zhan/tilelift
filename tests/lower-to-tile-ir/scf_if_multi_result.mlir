// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=scf.if

// CHECK-LABEL: func.func @scf_if_multi_result
// CHECK: arith.select
// CHECK: arith.select
// CHECK: tt.store
// CHECK: tt.store

module {
  func.func @scf_if_multi_result(%out0: memref<?xf32>, %out1: memref<?xf32>) {
    %one = arith.constant 1.000000e+00 : f32
    %two = arith.constant 2.000000e+00 : f32
    affine.parallel (%tid) = (0) to (4) {
      %is_even = arith.cmpi eq, %tid, %tid : index
      %pair:2 = scf.if %is_even -> (f32, f32) {
        scf.yield %one, %two : f32, f32
      } else {
        scf.yield %two, %one : f32, f32
      }
      affine.store %pair#0, %out0[%tid] : memref<?xf32>
      affine.store %pair#1, %out1[%tid] : memref<?xf32>
    }
    return
  }
}
