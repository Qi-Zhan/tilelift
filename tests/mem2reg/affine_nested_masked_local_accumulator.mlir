// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @affine_nested_masked_local_accumulator
// CHECK-NOT: tt.make_ptr
// CHECK: affine.for {{.*}} iter_args
// CHECK: scf.for {{.*}} iter_args
// CHECK-NOT: tt.load {{.*}}%{{.*}}local
// CHECK-NOT: tt.store {{.*}}%{{.*}}local
// CHECK: return

module {
  func.func @affine_nested_masked_local_accumulator(%out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %zero = arith.constant 0.000000e+00 : f32
    %one = arith.constant 1.000000e+00 : f32
    %outer_limit = tt.splat %c3 : index -> tensor<4xindex>
    %inner_limit = tt.splat %c2 : index -> tensor<4xindex>
    %outer_mask = arith.cmpi slt, %idx, %outer_limit : tensor<4xindex>
    %inner_mask = arith.cmpi slt, %idx, %inner_limit : tensor<4xindex>
    %mask = arith.andi %outer_mask, %inner_mask : tensor<4xi1>
    %init = tt.splat %zero : f32 -> tensor<4xf32>
    %step = tt.splat %one : f32 -> tensor<4xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %init : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    %result = affine.for %i = 0 to 1 iter_args(%acc = %init) -> (tensor<4xf32>) {
      %reset = arith.select %outer_mask, %init, %acc : tensor<4xi1>, tensor<4xf32>
      tt.store %local_ptr, %reset mask %outer_mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
      %inner = scf.for %j = %c0 to %c1 step %c1 iter_args(%inner_acc = %reset) -> (tensor<4xf32>) {
        %old = tt.load %local_ptr mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
        %next = arith.addf %old, %step : tensor<4xf32>
        tt.store %local_ptr, %next mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
        scf.yield %next : tensor<4xf32>
      }
      affine.yield %inner : tensor<4xf32>
    }
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %out_ptr, %result mask %outer_mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    return
  }
}
