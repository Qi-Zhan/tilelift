// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @preserve_init_before_unpromoted_loop
// CHECK: tt.store {{.*}} : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
// CHECK: affine.for
// CHECK: tt.load
// CHECK: tt.store

module {
  func.func @preserve_init_before_unpromoted_loop(%out: !tt.ptr<f32>) {
    %local_a = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 0 : i64} : <f32>
    %local_b = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 1 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %zero = arith.constant 0.000000e+00 : f32
    %init = tt.splat %zero : f32 -> tensor<4xf32>
    %local_a_ptr = tt.addptr %local_a, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    %local_b_ptr = tt.addptr %local_b, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_a_ptr, %init : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    affine.for %i = 0 to 2 {
      %old = tt.load %local_a_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
      tt.store %local_b_ptr, %old : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    }
    %loaded = tt.load %local_a_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %keep_b = tt.load %local_b_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %result = arith.addf %loaded, %keep_b : tensor<4xf32>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %out_ptr, %result : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    return
  }
}
