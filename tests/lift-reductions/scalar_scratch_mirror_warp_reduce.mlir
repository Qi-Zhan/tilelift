// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lift-reductions)' | %FileCheck %s --implicit-check-not=tilelift.reduce

// CHECK-LABEL: func.func @scalar_scratch_mirror_warp_reduce
// CHECK: tt.warp.reduce {{.*}} mode = "bfly"
// CHECK: arith.addf
// CHECK: tt.reduce.return
// CHECK-NOT: func.call @__nvvm_shfl_sync_bfly_f32

module {
  func.func @scalar_scratch_mirror_warp_reduce(%out: memref<1xf32>) {
    %init = arith.constant 1.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c16_i32 = arith.constant 16 : i32
    %c31_i32 = arith.constant 31 : i32
    %c-1_i32 = arith.constant -1 : i32
    %scratch = memref.alloca() : memref<f32>
    affine.parallel (%tid) = (0) to (32) {
      affine.store %init, %scratch[] : memref<f32>
      %reduced:2 = scf.while (%mask = %c16_i32, %val = %init) : (i32, f32) -> (f32, i32) {
        %keep_going = arith.cmpi sge, %mask, %c1_i32 : i32
        scf.condition(%keep_going) %val, %mask : f32, i32
      } do {
      ^bb0(%cur: f32, %mask: i32):
        %loaded = affine.load %scratch[] : memref<f32>
        %other = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %loaded, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %sum = arith.addf %cur, %other : f32
        affine.store %sum, %scratch[] : memref<f32>
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %sum : i32, f32
      }
      memref.store %reduced#0, %out[%c0] : memref<1xf32>
    }
    return
  }
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32
}
