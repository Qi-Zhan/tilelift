// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=memref.alloca

// CHECK-LABEL: func.func @thread_local_alloca_context
// CHECK: %[[LANE:.*]] = tt.make_range 0 to 4 : tensor<4xindex>
// CHECK: %[[LOCAL:.*]] = tt.make_ptr
// CHECK-SAME: tile.alloc_context_rank = 1
// CHECK-SAME: tile.alloc_shape = array<i64: 4>
// CHECK-SAME: tile.alloca
// CHECK: tt.addptr %[[LOCAL]], %[[LANE]] : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
// CHECK-NOT: tt.splat {{.*}}!tt.ptr<f32>

module {
  func.func @thread_local_alloca_context(%out: memref<?xf32>) {
    %one = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (4) {
      %local = memref.alloca() : memref<f32>
      affine.store %one, %local[] : memref<f32>
      %value = affine.load %local[] : memref<f32>
      affine.store %value, %out[%tid] : memref<?xf32>
    }
    return
  }
}
