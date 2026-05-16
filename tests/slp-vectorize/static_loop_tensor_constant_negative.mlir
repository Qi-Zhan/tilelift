// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-slp-vectorize)' | %FileCheck %s

// CHECK-LABEL: func.func @static_loop_tensor_constant_negative
// CHECK: affine.for
// CHECK: arith.constant dense
// CHECK: tt.store
// CHECK-NOT: tensor<8x4xf32>
func.func @static_loop_tensor_constant_negative(%out: !tt.ptr<f32>) {
  %idx = tt.make_range 0 to 8 : tensor<8xindex>
  affine.for %lane = 0 to 4 {
    %lane_s = tt.splat %lane : index -> tensor<8xindex>
    %c4 = arith.constant 4 : index
    %c4_s = tt.splat %c4 : index -> tensor<8xindex>
    %base = arith.muli %idx, %c4_s : tensor<8xindex>
    %off = arith.addi %base, %lane_s : tensor<8xindex>
    %ptr = tt.addptr %out, %off : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    %value = arith.constant dense<1.000000e+00> : tensor<8xf32>
    tt.store %ptr, %value : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  }
  return
}
