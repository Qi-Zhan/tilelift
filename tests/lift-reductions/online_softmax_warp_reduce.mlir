// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lift-reductions)' | %FileCheck %s --implicit-check-not=tt.block.reduce --implicit-check-not=tilelift.reduce

// CHECK-LABEL: func.func @online_softmax_warp_reduce
// CHECK: tt.warp.reduce {{.*}} mode = "down"
// CHECK: scf.if
// CHECK: math.exp
// CHECK: tt.reduce.return

module {
  func.func @online_softmax_warp_reduce(%out: memref<2xf32>) {
    %sum0 = arith.constant 0.000000e+00 : f32
    %max0 = arith.constant -3.40282347E+38 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c16_i32 = arith.constant 16 : i32
    %c31_i32 = arith.constant 31 : i32
    %c-1_i32 = arith.constant -1 : i32
    affine.parallel (%tid) = (0) to (32) {
      %reduced:3 = scf.while (%mask = %c16_i32, %sum = %sum0, %max = %max0) : (i32, f32, f32) -> (f32, f32, i32) {
        %keep_going = arith.cmpi sgt, %mask, %c0_i32 : i32
        scf.condition(%keep_going) %sum, %max, %mask : f32, f32, i32
      } do {
      ^bb0(%sum: f32, %max: f32, %mask: i32):
        %other_max = func.call @__nvvm_shfl_sync_down_f32(%c-1_i32, %max, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %other_sum = func.call @__nvvm_shfl_sync_down_f32(%c-1_i32, %sum, %mask, %c31_i32) : (i32, f32, i32, i32) -> f32
        %take_other = arith.cmpf ogt, %other_max, %max : f32
        %new_max = arith.select %take_other, %other_max, %max : f32
        %scaled:2 = scf.if %take_other -> (f32, f32) {
          %delta = arith.subf %max, %other_max : f32
          %scale = math.exp %delta : f32
          %scaled_sum = arith.mulf %sum, %scale : f32
          scf.yield %other_sum, %scaled_sum : f32, f32
        } else {
          %delta = arith.subf %other_max, %max : f32
          %scale = math.exp %delta : f32
          %scaled_other = arith.mulf %other_sum, %scale : f32
          scf.yield %scaled_other, %sum : f32, f32
        }
        %new_sum = arith.addf %scaled#1, %scaled#0 : f32
        %next = arith.shrsi %mask, %c1_i32 : i32
        scf.yield %next, %new_sum, %new_max : i32, f32, f32
      }
      memref.store %reduced#0, %out[%c0] : memref<2xf32>
      memref.store %reduced#1, %out[%c1] : memref<2xf32>
    }
    return
  }
  func.func private @__nvvm_shfl_sync_down_f32(i32, f32, i32, i32) -> f32
}
