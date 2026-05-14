// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel --implicit-check-not=affine.if --implicit-check-not=affine.load --implicit-check-not=affine.store --implicit-check-not=memref.load --implicit-check-not=memref.store --implicit-check-not=tt.warp.reduce --implicit-check-not=tilelift.reduce.validity --implicit-check-not=lane_predicate --implicit-check-not=axis_predicate --implicit-check-not=pred.and

// CHECK-LABEL: func.func @launch_sgemv_k32_f32_block(
// CHECK-SAME: %[[A:arg[0-9]+]]: !tt.ptr<f32>
// CHECK-SAME: %[[X:arg[0-9]+]]: !tt.ptr<f32>
// CHECK-SAME: %[[Y:arg[0-9]+]]: !tt.ptr<f32>
// CHECK: tt.get_program_id x : i32
// CHECK: %[[LANE_1D:[0-9]+]] = tt.make_range 0 to 32 : tensor<32xindex>
// CHECK: %[[LANE_EXP:[0-9]+]] = tt.expand_dims %[[LANE_1D]], 1 : tensor<32xindex> -> tensor<32x1xindex>
// CHECK: %[[LANE:[0-9]+]] = tt.broadcast %[[LANE_EXP]] : tensor<32x1xindex> -> tensor<32x4xindex>
// CHECK: %[[COL_1D:[0-9]+]] = tt.make_range 0 to 4 : tensor<4xindex>
// CHECK: %[[COL_EXP:[0-9]+]] = tt.expand_dims %[[COL_1D]], 0 : tensor<4xindex> -> tensor<1x4xindex>
// CHECK: %[[COL:[0-9]+]] = tt.broadcast %[[COL_EXP]] : tensor<1x4xindex> -> tensor<32x4xindex>
// CHECK: %[[BOUND:[0-9]+]] = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 4 + s0 - 1 >= 0)"(%[[COL]], {{.*}}, {{.*}}) : (tensor<32x4xindex>, tensor<32x4xindex>, tensor<32x4xindex>) -> tensor<32x4xi1>
// CHECK: %[[A_PTR:[0-9]+]] = tt.addptr %[[A]], {{.*}} : !tt.ptr<f32>, tensor<32x4xindex> -> tensor<32x4x!tt.ptr<f32>>
// CHECK: %[[A_VAL:[0-9]+]] = tt.load %[[A_PTR]] mask %[[BOUND]] : tensor<32x4xi1> : tensor<32x4x!tt.ptr<f32>> -> tensor<32x4xf32>
// CHECK: %[[X_PTR:[0-9]+]] = tt.addptr %[[X]], {{.*}} : !tt.ptr<f32>, tensor<32x4xindex> -> tensor<32x4x!tt.ptr<f32>>
// CHECK: %[[X_VAL:[0-9]+]] = tt.load %[[X_PTR]] mask %[[BOUND]] : tensor<32x4xi1> : tensor<32x4x!tt.ptr<f32>> -> tensor<32x4xf32>
// CHECK: %[[MUL:[0-9]+]] = arith.mulf %[[A_VAL]], %[[X_VAL]] : tensor<32x4xf32>
// CHECK: %[[REDUCE:[0-9]+]] = tt.reduce %[[MUL]] axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "warp"} {
// CHECK: ^bb0(%[[LHS:arg[0-9]+]]: f32, %[[RHS:arg[0-9]+]]: f32):
// CHECK: %[[SUM:[0-9]+]] = arith.addf %[[LHS]], %[[RHS]] : f32
// CHECK: tt.reduce.return %[[SUM]] : f32
// CHECK: } : (tensor<32x4xf32>) -> tensor<4xf32>
// CHECK: %[[REDUCE_EXP:[0-9]+]] = tt.expand_dims %[[REDUCE]], 0 : tensor<4xf32> -> tensor<1x4xf32>
// CHECK: %[[REDUCE_BCAST:[0-9]+]] = tt.broadcast %[[REDUCE_EXP]] : tensor<1x4xf32> -> tensor<32x4xf32>
// CHECK: %[[LANE_MASK:[0-9]+]] = tt.mask "(d0) : (d0 mod 32 == 0)"(%[[LANE]]) : (tensor<32x4xindex>) -> tensor<32x4xi1>
// CHECK: %[[STORE_MASK:[0-9]+]] = arith.andi %[[BOUND]], %[[LANE_MASK]] : tensor<32x4xi1>
// CHECK: %[[Y_PTR:[0-9]+]] = tt.addptr %[[Y]], {{.*}} : !tt.ptr<f32>, tensor<32x4xindex> -> tensor<32x4x!tt.ptr<f32>>
// CHECK: tt.store %[[Y_PTR]], %[[REDUCE_BCAST]] mask %[[STORE_MASK]] : tensor<32x4xi1> : tensor<32x4x!tt.ptr<f32>>, tensor<32x4xf32>

#set = affine_set<(d0)[s0, s1] : (-d0 - s1 * 4 + s0 - 1 >= 0)>
#set1 = affine_set<(d0) : (d0 mod 32 == 0)>

module {
  func.func @launch_sgemv_k32_f32_block(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32) attributes {tile.extracted_block} {
    %c-1 = arith.constant -1 : index
    %c-32 = arith.constant -32 : index
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c4_i32 = arith.constant 4 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i32 to index
    %3 = arith.index_cast %1 : index to i32
    %4 = arith.muli %3, %c4_i32 : i32
    affine.parallel (%arg5, %arg6) = (0, 0) to (32, 4) {
      %5 = arith.subi %c-1, %arg5 : index
      %6 = arith.cmpi slt, %arg5, %c0 : index
      %7 = arith.select %6, %5, %arg5 : index
      %8 = arith.divsi %7, %c32 : index
      %9 = arith.subi %c-1, %8 : index
      %10 = arith.select %6, %9, %8 : index
      %11 = arith.remsi %arg5, %c32 : index
      %12 = arith.addi %11, %c32 : index
      %13 = arith.cmpi slt, %11, %c0 : index
      %14 = arith.select %13, %12, %11 : index
      %15 = arith.index_cast %arg6 : index to i32
      %16 = arith.addi %4, %15 : i32
      %17 = arith.muli %16, %arg4 : i32
      %18 = arith.index_cast %17 : i32 to index
      affine.if #set(%arg6)[%2, %1] {
        %19 = arith.addi %18, %arg5 : index
        %20 = arith.muli %10, %c-32 : index
        %21 = arith.addi %19, %20 : index
        %22 = memref.load %arg0[%21] : memref<?xf32>
        %23 = memref.load %arg1[%14] : memref<?xf32>
        %24 = arith.mulf %22, %23 : f32
        %25 = tt.warp.reduce %24 mode = "bfly" {
        ^bb0(%arg7: f32, %arg8: f32):
          %26 = arith.addf %arg7, %arg8 : f32
          tt.reduce.return %26 : f32
        } : (f32) -> f32
        affine.if #set1(%arg5) {
          affine.store %25, %arg2[%arg6 + %1 * 4] : memref<?xf32>
        }
      }
    }
    return
  }
}
