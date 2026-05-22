// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.if --implicit-check-not=affine.store

#set = affine_set<(d0) : (d0 == 0)>

// CHECK-LABEL: func.func @affine_if_else_store
// CHECK: arith.cmpi eq
// CHECK: tt.store
// CHECK: arith.xori
// CHECK: tt.store

module {
  func.func @affine_if_else_store(%out: memref<?xf32>) {
    %zero = arith.constant 0.000000e+00 : f32
    %one = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (4) {
      affine.if #set(%tid) {
        affine.store %zero, %out[%tid] : memref<?xf32>
      } else {
        affine.store %one, %out[%tid] : memref<?xf32>
      }
    }
    return
  }
}
