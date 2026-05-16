// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=memref.alloca

// CHECK-LABEL: func.func @local_alloca_attrs
// CHECK: tt.make_ptr
// CHECK-SAME: tile.alloc_shape = array<i64: 4>
// CHECK-SAME: tile.alloca
// CHECK-SAME: tile.ptr_id

module {
  func.func @local_alloca_attrs(%out: memref<?xf32>) {
    %local = memref.alloca() : memref<4xf32>
    %one = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (4) {
      affine.store %one, %local[%tid] : memref<4xf32>
      %value = affine.load %local[%tid] : memref<4xf32>
      affine.store %value, %out[%tid] : memref<?xf32>
    }
    return
  }
}
