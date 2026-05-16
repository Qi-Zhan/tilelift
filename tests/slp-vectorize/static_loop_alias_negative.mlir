// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-slp-vectorize)' | %FileCheck %s

// CHECK-LABEL: func.func @static_loop_alias_negative
// CHECK: affine.for
// CHECK: tt.load
// CHECK: tt.store
// CHECK-NOT: tensor<8x4xf32>
func.func @static_loop_alias_negative(%buf: !tt.ptr<f32>) {
  %idx = tt.make_range 0 to 8 : tensor<8xindex>
  affine.for %lane = 0 to 4 {
    %lane_s = tt.splat %lane : index -> tensor<8xindex>
    %c4 = arith.constant 4 : index
    %c4_s = tt.splat %c4 : index -> tensor<8xindex>
    %base = arith.muli %idx, %c4_s : tensor<8xindex>
    %load_off = arith.addi %base, %lane_s : tensor<8xindex>
    %load_ptr = tt.addptr %buf, %load_off : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    %v = tt.load %load_ptr : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
    %one = arith.constant 1 : index
    %one_s = tt.splat %one : index -> tensor<8xindex>
    %store_off = arith.addi %load_off, %one_s : tensor<8xindex>
    %store_ptr = tt.addptr %buf, %store_off : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %store_ptr, %v : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  }
  return
}
