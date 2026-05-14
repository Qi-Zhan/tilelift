// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel --implicit-check-not=affine.load --implicit-check-not=affine.store --implicit-check-not=tt.block.reduce

// CHECK-LABEL: func.func @block_reduce_2d(
// CHECK-SAME: %[[IN:arg[0-9]+]]: !tt.ptr<f32>
// CHECK-SAME: %[[OUT:arg[0-9]+]]: !tt.ptr<f32>
// CHECK: %[[VAL:[0-9]+]] = tt.load {{.*}} : tensor<8x32x!tt.ptr<f32>> -> tensor<8x32xf32>
// CHECK: %[[REDUCE_LANE:[0-9]+]] = tt.reduce %[[VAL]] axis = 1 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
// CHECK: ^bb0(%[[LHS0:arg[0-9]+]]: f32, %[[RHS0:arg[0-9]+]]: f32):
// CHECK: %[[SUM0:[0-9]+]] = arith.addf %[[LHS0]], %[[RHS0]] : f32
// CHECK: tt.reduce.return %[[SUM0]] : f32
// CHECK: } : (tensor<8x32xf32>) -> tensor<8xf32>
// CHECK: %[[REDUCE_BLOCK:[0-9]+]] = tt.reduce %[[REDUCE_LANE]] axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
// CHECK: ^bb0(%[[LHS1:arg[0-9]+]]: f32, %[[RHS1:arg[0-9]+]]: f32):
// CHECK: %[[SUM1:[0-9]+]] = arith.addf %[[LHS1]], %[[RHS1]] : f32
// CHECK: tt.reduce.return %[[SUM1]] : f32
// CHECK: } : (tensor<8xf32>) -> f32
// CHECK: %[[BCAST:[0-9]+]] = tt.splat %[[REDUCE_BLOCK]] : f32 -> tensor<8x32xf32>
// CHECK: tt.store {{.*}}, %[[BCAST]] : tensor<8x32x!tt.ptr<f32>>, tensor<8x32xf32>

module {
  func.func @block_reduce_2d(%arg0: memref<8x32xf32>, %arg1: memref<8x32xf32>) attributes {tile.extracted_block} {
    affine.parallel (%i, %j) = (0, 0) to (8, 32) {
      %v = affine.load %arg0[%i, %j] : memref<8x32xf32>
      %r = tt.block.reduce %v mode = "bfly" {
      ^bb0(%lhs: f32, %rhs: f32):
        %sum = arith.addf %lhs, %rhs : f32
        tt.reduce.return %sum : f32
      } : (f32) -> f32
      affine.store %r, %arg1[%i, %j] : memref<8x32xf32>
    }
    return
  }
}
