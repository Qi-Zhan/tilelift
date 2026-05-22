// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s

// CHECK-LABEL: func.func @warp_reduce_shfl_idx_broadcast
// CHECK: tt.reduce
// CHECK: tt.splat
// CHECK-NOT: func.call @__nvvm_shfl_sync_idx_f32
// CHECK: tt.store

module {
  func.func @warp_reduce_shfl_idx_broadcast(%out: memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c31_i32 = arith.constant 31 : i32
    %c-1_i32 = arith.constant -1 : i32
    affine.parallel (%tid) = (0) to (32) {
      %tid_i32 = arith.index_cast %tid : index to i32
      %value = arith.sitofp %tid_i32 : i32 to f32
      %reduced = tt.warp.reduce %value mode = "down" {
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = arith.addf %lhs, %rhs : f32
        tt.reduce.return %sum : f32
      } : (f32) -> f32
      %broadcast = func.call @__nvvm_shfl_sync_idx_f32(%c-1_i32, %reduced, %c0_i32, %c31_i32) : (i32, f32, i32, i32) -> f32
      memref.store %broadcast, %out[%c0] : memref<?xf32>
    }
    return
  }
  func.func private @__nvvm_shfl_sync_idx_f32(i32, f32, i32, i32) -> f32
}
