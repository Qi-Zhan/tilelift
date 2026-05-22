// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=memref.cast

// CHECK-LABEL: func.func @memref_cast_alias
// CHECK: tt.make_ptr
// CHECK: tt.store
// CHECK: tt.load
// CHECK: tt.store

module {
  func.func @memref_cast_alias(%out: memref<4xf32>) {
    %one = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (4) {
      %local = memref.alloca() : memref<4xf32>
      %cast = memref.cast %local : memref<4xf32> to memref<?xf32>
      memref.store %one, %cast[%tid] : memref<?xf32>
      %value = memref.load %cast[%tid] : memref<?xf32>
      memref.store %value, %out[%tid] : memref<4xf32>
    }
    return
  }
}
