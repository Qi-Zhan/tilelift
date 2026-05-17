// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-assign-layout)' | %FileCheck %s --implicit-check-not="tensor<32xf32>"

// CHECK-LABEL: func.func @reduce_user_keep
// CHECK: tt.reduce {{.*}} axis = 1
// CHECK: tt.store {{.*}} : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
func.func @reduce_user_keep(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
  %rows = tt.make_range 0 to 8 : tensor<8xindex>
  %lanes = tt.make_range 0 to 4 : tensor<4xindex>
  %lanes_e = tt.expand_dims %lanes, 0 : tensor<4xindex> -> tensor<1x4xindex>
  %lanes_b = tt.broadcast %lanes_e : tensor<1x4xindex> -> tensor<8x4xindex>
  %rows_e = tt.expand_dims %rows, 1 : tensor<8xindex> -> tensor<8x1xindex>
  %rows_b = tt.broadcast %rows_e : tensor<8x1xindex> -> tensor<8x4xindex>
  %c4 = arith.constant 4 : index
  %c4s = tt.splat %c4 : index -> tensor<8x4xindex>
  %row_base = arith.muli %rows_b, %c4s : tensor<8x4xindex>
  %off = arith.addi %row_base, %lanes_b : tensor<8x4xindex>
  %ptr = tt.addptr %in, %off : !tt.ptr<f32>, tensor<8x4xindex> -> tensor<8x4x!tt.ptr<f32>>
  %v = tt.load %ptr : tensor<8x4x!tt.ptr<f32>> -> tensor<8x4xf32>
  %sum = tt.reduce %v axis = 1 {
  ^bb0(%lhs: f32, %rhs: f32):
    %next = arith.addf %lhs, %rhs : f32
    tt.reduce.return %next : f32
  } : (tensor<8x4xf32>) -> tensor<8xf32>
  %outp = tt.addptr %out, %rows : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %outp, %sum : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  return
}
