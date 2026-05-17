// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-slp-vectorize)' | %FileCheck %s --implicit-check-not=affine.for

// CHECK-LABEL: func.func @static_loop_iv_scalar_expr
// CHECK: arith.muli {{.*}} : tensor<8x2xindex>
// CHECK: tt.store {{.*}} : tensor<8x2x!tt.ptr<f32>>, tensor<8x2xf32>
func.func @static_loop_iv_scalar_expr(%out: !tt.ptr<f32>, %in: !tt.ptr<f32>) {
  %idx = tt.make_range 0 to 8 : tensor<8xindex>
  %in_ptr = tt.addptr %in, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  %v = tt.load %in_ptr : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
  %c16 = arith.constant 16 : index
  affine.for %lane = 0 to 2 {
    %lane_step = arith.muli %lane, %c16 : index
    %lane_step_s = tt.splat %lane_step : index -> tensor<8xindex>
    %ptr = tt.addptr %out, %lane_step_s : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %ptr, %v : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  }
  return
}
