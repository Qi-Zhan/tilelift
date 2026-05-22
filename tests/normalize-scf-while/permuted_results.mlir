// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-normalize-scf-while)' | %FileCheck %s --implicit-check-not=scf.while

// CHECK-LABEL: func.func @permuted_results
// CHECK: %[[TRIP:.*]] = arith.constant 5 : index
// CHECK: %[[FOR:.*]]:3 = scf.for {{.*}} to %[[TRIP]] {{.*}} -> (i32, f32, f32)
// CHECK: scf.yield
// CHECK: memref.store %[[FOR]]#1
// CHECK: memref.store %[[FOR]]#2
// CHECK: memref.store %[[FOR]]#0

module {
  func.func @permuted_results(%sum_out: memref<1xf32>, %max_out: memref<1xf32>, %mask_out: memref<1xi32>) {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c16_i32 = arith.constant 16 : i32
    %sum0 = arith.constant 0.000000e+00 : f32
    %max0 = arith.constant -3.40282347E+38 : f32
    %result:3 = scf.while (%mask = %c16_i32, %sum = %sum0, %max = %max0) : (i32, f32, f32) -> (f32, f32, i32) {
      %keep_going = arith.cmpi sgt, %mask, %c0_i32 : i32
      scf.condition(%keep_going) %sum, %max, %mask : f32, f32, i32
    } do {
    ^bb0(%sum: f32, %max: f32, %mask: i32):
      %next_sum = arith.addf %sum, %max : f32
      %next_mask = arith.shrsi %mask, %c1_i32 : i32
      scf.yield %next_mask, %next_sum, %max : i32, f32, f32
    }
    memref.store %result#0, %sum_out[%c0] : memref<1xf32>
    memref.store %result#1, %max_out[%c0] : memref<1xf32>
    memref.store %result#2, %mask_out[%c0] : memref<1xi32>
    return
  }
}
