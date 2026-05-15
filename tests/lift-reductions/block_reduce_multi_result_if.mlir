// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lift-reductions)' | %FileCheck %s --implicit-check-not=tt.warp.reduce --implicit-check-not=tilelift.reduce

// CHECK-LABEL: func.func @block_reduce_multi_result_if
// CHECK-DAG: %[[A:.*]] = arith.constant 1.000000e+00 : f32
// CHECK-DAG: %[[B:.*]] = arith.constant 2.000000e+00 : f32
// CHECK: tt.block.reduce %[[A]] mode = "bfly"
// CHECK: tt.block.reduce %[[B]] mode = "bfly"

#set0 = affine_set<(d0) : (d0 mod 32 == 0)>

module {
  func.func @block_reduce_multi_result_if(%out: memref<2xf32>) {
    %a_init = arith.constant 1.000000e+00 : f32
    %b_init = arith.constant 2.000000e+00 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1_i32 = arith.constant 1 : i32
    %c16_i32 = arith.constant 16 : i32
    %c31_i32 = arith.constant 31 : i32
    %c-1_i32 = arith.constant -1 : i32
    %a_scratch = memref.alloca() : memref<32xf32>
    %b_scratch = memref.alloca() : memref<32xf32>
    affine.parallel (%tid) = (0) to (1024) {
      %a_partial:2 = scf.while (%mask = %c16_i32, %val = %a_init) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %sum = arith.addf %cur, %other : f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %sum : i32, f32
      }
      %b_partial:2 = scf.while (%mask = %c16_i32, %val = %b_init) : (i32, f32) -> (f32, i32) {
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
        affine.store %a_partial#0, %a_scratch[%c0] : memref<32xf32>
        affine.store %b_partial#0, %b_scratch[%c0] : memref<32xf32>
      }
      %loaded:2 = affine.if #set0(%tid) -> (f32, f32) {
        %a = memref.load %a_scratch[%c0] : memref<32xf32>
        %b = memref.load %b_scratch[%c0] : memref<32xf32>
        affine.yield %a, %b : f32, f32
      } else {
        affine.yield %zero, %zero : f32, f32
      }
      %a_final:2 = scf.while (%mask = %c16_i32, %val = %loaded#0) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %sum = arith.addf %cur, %other : f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %sum : i32, f32
      }
      %b_final:2 = scf.while (%mask = %c16_i32, %val = %loaded#1) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %sum = arith.addf %cur, %other : f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %sum : i32, f32
      }
      memref.store %a_final#0, %out[%c0] : memref<2xf32>
      memref.store %b_final#0, %out[%c1] : memref<2xf32>
    }
    return
  }
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32
}
