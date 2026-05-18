// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-assign-layout)' | %FileCheck %s --implicit-check-not="tt.store {{.*}} : tensor<2x2x!tt.ptr<f32>>, tensor<2x2xf32>"

// CHECK-LABEL: func.func @loop_carried_flattened
// CHECK: tt.make_range 0 to 4 : tensor<4xindex>
// CHECK: affine.for {{.*}} iter_args({{.*}}) -> (tensor<4xf32>)
// CHECK: tt.store {{.*}} : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
func.func @loop_carried_flattened(%arg0: !tt.ptr<f32>) {
  %c0 = arith.constant 0.000000e+00 : f32
  %c2 = arith.constant 2 : index
  %rows = tt.make_range 0 to 2 : tensor<2xindex>
  %cols = tt.make_range 0 to 2 : tensor<2xindex>
  %rows_e = tt.expand_dims %rows, 1 : tensor<2xindex> -> tensor<2x1xindex>
  %rows_b = tt.broadcast %rows_e : tensor<2x1xindex> -> tensor<2x2xindex>
  %cols_e = tt.expand_dims %cols, 0 : tensor<2xindex> -> tensor<1x2xindex>
  %cols_b = tt.broadcast %cols_e : tensor<1x2xindex> -> tensor<2x2xindex>
  %c2s = tt.splat %c2 : index -> tensor<2x2xindex>
  %row_off = arith.muli %rows_b, %c2s : tensor<2x2xindex>
  %off = arith.addi %row_off, %cols_b : tensor<2x2xindex>
  %ptr = tt.addptr %arg0, %off : !tt.ptr<f32>, tensor<2x2xindex> -> tensor<2x2x!tt.ptr<f32>>
  %init = tt.splat %c0 : f32 -> tensor<2x2xf32>
  %res = affine.for %i = 0 to 2 iter_args(%acc = %init) -> (tensor<2x2xf32>) {
    %sum = arith.addf %acc, %init : tensor<2x2xf32>
    affine.yield %sum : tensor<2x2xf32>
  }
  tt.store %ptr, %res : tensor<2x2x!tt.ptr<f32>>, tensor<2x2xf32>
  return
}
