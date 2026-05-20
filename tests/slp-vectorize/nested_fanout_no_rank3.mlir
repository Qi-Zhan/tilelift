// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-slp-vectorize)' | %FileCheck %s --implicit-check-not="tensor<8x2x2"

// CHECK-LABEL: func.func @nested_fanout_no_rank3
// CHECK: affine.for
// CHECK: tt.store {{.*}} : tensor<8x2x!tt.ptr<f32>>, tensor<8x2xf32>
func.func @nested_fanout_no_rank3(%out: !tt.ptr<f32>, %in: !tt.ptr<f32>) {
  %idx = tt.make_range 0 to 8 : tensor<8xindex>
  %in_ptr = tt.addptr %in, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  %v = tt.load %in_ptr : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
  %c16 = arith.constant 16 : index
  %c16_s = tt.splat %c16 : index -> tensor<8xindex>
  affine.for %i = 0 to 2 {
    %i_s = tt.splat %i : index -> tensor<8xindex>
    %row = arith.muli %i_s, %c16_s : tensor<8xindex>
    affine.for %j = 0 to 2 {
      %j_s = tt.splat %j : index -> tensor<8xindex>
      %off = arith.addi %row, %j_s : tensor<8xindex>
      %ptr = tt.addptr %out, %off : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
      tt.store %ptr, %v : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    }
  }
  return
}
