// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=memref.alloca

// CHECK-LABEL: func.func @dynamic_alloca_shape_from_access
// CHECK: tt.make_ptr
// CHECK-SAME: tile.alloc_shape = array<i64: 1024>
// CHECK-SAME: tile.alloca

module {
  func.func @dynamic_alloca_shape_from_access(%out: memref<?xf32>, %n: index) {
    %shared = memref.alloca(%n) : memref<?xf32>
    %one = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (symbol(%n)) {
      affine.store %one, %shared[%tid] : memref<?xf32>
      %value = affine.load %shared[%tid] : memref<?xf32>
      affine.store %value, %out[%tid] : memref<?xf32>
    }
    return
  }
}
