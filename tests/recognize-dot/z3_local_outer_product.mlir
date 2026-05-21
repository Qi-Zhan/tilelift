// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-recognize-dot)' | %FileCheck %s

// CHECK-LABEL: func.func @z3_local_outer_product
// CHECK: tt.dot {{.*}} : tensor<2x2x2x1xf32>, tensor<2x2x1x3xf32>, tensor<2x2x2x3xf32> -> tensor<2x2x2x3xf32>
// CHECK: tt.store
// CHECK-NOT: math.fma
// CHECK-NOT: tilelift.z3_local_dot_candidate

module {
  func.func @z3_local_outer_product() {
    %local_a = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 2, 2, 2>, tile.ptr_id = 0 : i64} : <f32>
    %local_b = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 2, 2, 3>, tile.ptr_id = 1 : i64} : <f32>
    %local_acc = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 2, 2, 2, 3>, tile.ptr_id = 2 : i64} : <f32>
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c12 = arith.constant 12 : index
    %r = tt.make_range 0 to 2 : tensor<2xindex>
    %d0e = tt.expand_dims %r, 1 : tensor<2xindex> -> tensor<2x1xindex>
    %d0 = tt.broadcast %d0e : tensor<2x1xindex> -> tensor<2x2xindex>
    %d1e = tt.expand_dims %r, 0 : tensor<2xindex> -> tensor<1x2xindex>
    %d1 = tt.broadcast %d1e : tensor<1x2xindex> -> tensor<2x2xindex>
    %s2 = tt.splat %c2 : index -> tensor<2x2xindex>
    %s3 = tt.splat %c3 : index -> tensor<2x2xindex>
    %s4 = tt.splat %c4 : index -> tensor<2x2xindex>
    %s6 = tt.splat %c6 : index -> tensor<2x2xindex>
    %s12 = tt.splat %c12 : index -> tensor<2x2xindex>
    %a_d0 = arith.muli %d0, %s4 : tensor<2x2xindex>
    %a_d1 = arith.muli %d1, %s2 : tensor<2x2xindex>
    %a_lane = arith.addi %a_d0, %a_d1 : tensor<2x2xindex>
    %b_d0 = arith.muli %d0, %s6 : tensor<2x2xindex>
    %b_d1 = arith.muli %d1, %s3 : tensor<2x2xindex>
    %b_lane = arith.addi %b_d0, %b_d1 : tensor<2x2xindex>
    %acc_d0 = arith.muli %d0, %s12 : tensor<2x2xindex>
    %acc_d1 = arith.muli %d1, %s6 : tensor<2x2xindex>
    %acc_lane = arith.addi %acc_d0, %acc_d1 : tensor<2x2xindex>
    affine.for %i = 0 to 2 {
      affine.for %j = 0 to 3 {
        %is = tt.splat %i : index -> tensor<2x2xindex>
        %js = tt.splat %j : index -> tensor<2x2xindex>
        %a_off = arith.addi %a_lane, %is : tensor<2x2xindex>
        %a_ptr = tt.addptr %local_a, %a_off : !tt.ptr<f32>, tensor<2x2xindex> -> tensor<2x2x!tt.ptr<f32>>
        %a = tt.load %a_ptr : tensor<2x2x!tt.ptr<f32>> -> tensor<2x2xf32>
        %b_off = arith.addi %b_lane, %js : tensor<2x2xindex>
        %b_ptr = tt.addptr %local_b, %b_off : !tt.ptr<f32>, tensor<2x2xindex> -> tensor<2x2x!tt.ptr<f32>>
        %b = tt.load %b_ptr : tensor<2x2x!tt.ptr<f32>> -> tensor<2x2xf32>
        %i3 = arith.muli %i, %c3 : index
        %i3s = tt.splat %i3 : index -> tensor<2x2xindex>
        %acc_ij = arith.addi %i3s, %js : tensor<2x2xindex>
        %acc_off = arith.addi %acc_lane, %acc_ij : tensor<2x2xindex>
        %acc_ptr = tt.addptr %local_acc, %acc_off : !tt.ptr<f32>, tensor<2x2xindex> -> tensor<2x2x!tt.ptr<f32>>
        %old = tt.load %acc_ptr : tensor<2x2x!tt.ptr<f32>> -> tensor<2x2xf32>
        %next = math.fma %a, %b, %old : tensor<2x2xf32>
        tt.store %acc_ptr, %next : tensor<2x2x!tt.ptr<f32>>, tensor<2x2xf32>
      }
    }
    return
  }
}
