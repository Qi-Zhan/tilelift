// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-assign-layout)' | %FileCheck %s --implicit-check-not="tt.store {{.*}} : tensor<2x3x!tt.ptr<f32>>, tensor<2x3xf32>"

// CHECK-LABEL: func.func @axis_order_contiguous_store
// CHECK: tt.make_range 0 to 6 : tensor<6xindex>
// CHECK: tt.addptr {{.*}} : !tt.ptr<f32>, tensor<6xindex> -> tensor<6x!tt.ptr<f32>>
// CHECK: tt.splat {{.*}} : f32 -> tensor<6xf32>
// CHECK: tt.store {{.*}} : tensor<6x!tt.ptr<f32>>, tensor<6xf32>
func.func @axis_order_contiguous_store(%dst: !tt.ptr<f32>) {
  %row = tt.make_range 0 to 2 : tensor<2xindex>
  %col = tt.make_range 0 to 3 : tensor<3xindex>
  %row_e = tt.expand_dims %row, 1 : tensor<2xindex> -> tensor<2x1xindex>
  %row_b = tt.broadcast %row_e : tensor<2x1xindex> -> tensor<2x3xindex>
  %col_e = tt.expand_dims %col, 0 : tensor<3xindex> -> tensor<1x3xindex>
  %col_b = tt.broadcast %col_e : tensor<1x3xindex> -> tensor<2x3xindex>
  %c2 = arith.constant 2 : index
  %c2s = tt.splat %c2 : index -> tensor<2x3xindex>
  %col_base = arith.muli %col_b, %c2s : tensor<2x3xindex>
  %off = arith.addi %row_b, %col_base : tensor<2x3xindex>
  %ptr = tt.addptr %dst, %off : !tt.ptr<f32>, tensor<2x3xindex> -> tensor<2x3x!tt.ptr<f32>>
  %cst = arith.constant 1.000000e+00 : f32
  %value = tt.splat %cst : f32 -> tensor<2x3xf32>
  tt.store %ptr, %value : tensor<2x3x!tt.ptr<f32>>, tensor<2x3xf32>
  return
}
