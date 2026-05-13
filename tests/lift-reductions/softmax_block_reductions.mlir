// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lift-reductions)' | %FileCheck %s --implicit-check-not=tt.warp.reduce --implicit-check-not=tilelift.reduce

// CHECK-LABEL: func.func @softmax_block_reductions
// CHECK: tt.block.reduce {{.*}} mode = "bfly"
// CHECK: func.call @__nv_fmaxf
// CHECK: tt.reduce.return
// CHECK: tt.block.reduce {{.*}} mode = "bfly"
// CHECK: arith.addf
// CHECK: tt.reduce.return
// CHECK-NOT: func.call @__nvvm_shfl_sync_idx
// CHECK-NOT: affine.if
// CHECK: return

#set0 = affine_set<(d0) : (d0 mod 32 == 0)>

module {
  func.func @softmax_block_reductions(%out: memref<2xf32>) {
    %zero = arith.constant 0.000000e+00 : f32
    %neg = arith.constant -3.40282347E+38 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c16_i32 = arith.constant 16 : i32
    %c31_i32 = arith.constant 31 : i32
    %c-1_i32 = arith.constant -1 : i32
    %max_scratch = memref.alloca() : memref<32xf32>
    %sum_scratch = memref.alloca() : memref<32xf32>
    affine.parallel (%tid) = (0) to (1024) {
      %max_partial:2 = scf.while (%mask = %c16_i32, %val = %neg) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %max = func.call @__nv_fmaxf(%cur, %other) : (f32, f32) -> f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %max : i32, f32
      }
      affine.if #set0(%tid) {
        affine.store %max_partial#0, %max_scratch[%c0] : memref<32xf32>
      }
      %max_loaded = memref.load %max_scratch[%c0] : memref<32xf32>
      %max_final:2 = scf.while (%mask = %c16_i32, %val = %max_loaded) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %max = func.call @__nv_fmaxf(%cur, %other) : (f32, f32) -> f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %max : i32, f32
      }
      %max_bcast = func.call @__nvvm_shfl_sync_idx_f32(%c-1_i32, %max_final#0, %c0_i32, %c31_i32) : (i32, f32, i32, i32) -> f32
      memref.store %max_bcast, %out[%c0] : memref<2xf32>

      %sum_partial:2 = scf.while (%mask = %c16_i32, %val = %zero) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %sum = arith.addf %cur, %other : f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %sum : i32, f32
      }
      affine.if #set0(%tid) {
        affine.store %sum_partial#0, %sum_scratch[%c0] : memref<32xf32>
      }
      %sum_loaded = memref.load %sum_scratch[%c0] : memref<32xf32>
      %sum_final:2 = scf.while (%mask = %c16_i32, %val = %sum_loaded) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %sum = arith.addf %cur, %other : f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %sum : i32, f32
      }
      %sum_bcast = func.call @__nvvm_shfl_sync_idx_f32(%c-1_i32, %sum_final#0, %c0_i32, %c31_i32) : (i32, f32, i32, i32) -> f32
      memref.store %sum_bcast, %out[%c1] : memref<2xf32>
    }
    return
  }
  func.func private @__nv_fmaxf(f32, f32) -> f32
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32
  func.func private @__nvvm_shfl_sync_idx_f32(i32, f32, i32, i32) -> f32
}
