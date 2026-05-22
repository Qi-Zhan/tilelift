// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=memref.alloca

// CHECK-LABEL: func.func @shared_alloca_shape_from_access
// CHECK: tt.make_ptr
// CHECK-SAME: tile.alloc_shape = array<i64: 16>
// CHECK-SAME: tile.alloca

module {
  func.func @shared_alloca_shape_from_access(%out: memref<?xf32>) {
    %shared = memref.alloca() : memref<1xf32>
    %one = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (8) {
      affine.store %one, %shared[%tid * 2 + 1] : memref<1xf32>
      %value = affine.load %shared[%tid * 2 + 1] : memref<1xf32>
      affine.store %value, %out[%tid] : memref<?xf32>
    }
    return
  }
}
