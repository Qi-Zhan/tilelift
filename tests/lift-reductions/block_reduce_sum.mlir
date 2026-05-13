// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lift-reductions)' | %FileCheck %s --implicit-check-not=tt.warp.reduce --implicit-check-not=tilelift.reduce

// CHECK-LABEL: func.func @block_reduce_sum
// CHECK: tt.block.reduce {{.*}} mode = "bfly"
// CHECK: arith.addf
// CHECK: tt.reduce.return

module {
  func.func @block_reduce_sum(%out: memref<1xf32>) {
    %cst = arith.constant 1.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c16_i32 = arith.constant 16 : i32
    %c31_i32 = arith.constant 31 : i32
    %c-1_i32 = arith.constant -1 : i32
    %scratch = memref.alloca() : memref<8xf32>
    affine.parallel (%tid) = (0) to (256) {
      %partial:2 = scf.while (%mask = %c16_i32, %val = %cst) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %sum = arith.addf %cur, %other : f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %sum : i32, f32
      }
      affine.store %partial#0, %scratch[%c0] : memref<8xf32>
      %loaded = memref.load %scratch[%c0] : memref<8xf32>
      %final:2 = scf.while (%mask = %c16_i32, %val = %loaded) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %cur, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %sum = arith.addf %cur, %other : f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %sum : i32, f32
      }
      memref.store %final#0, %out[%c0] : memref<1xf32>
    }
    return
  }
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32
}
