// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @local_mem2reg_affine_for
// CHECK-NOT: tt.make_ptr
// CHECK: affine.for {{.*}} iter_args
// CHECK-NOT: tt.load
// CHECK-NOT: tt.store {{.*}}%{{.*}}local
// CHECK: tt.store
// CHECK: return

module {
  func.func @local_mem2reg_affine_for(%out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %zero = arith.constant 0.000000e+00 : f32
    %one = arith.constant 1.000000e+00 : f32
    %init = tt.splat %zero : f32 -> tensor<4xf32>
    %step = tt.splat %one : f32 -> tensor<4xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %init : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    affine.for %i = 0 to 2 {
      %old = tt.load %local_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
      %next = arith.addf %old, %step : tensor<4xf32>
      tt.store %local_ptr, %next : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    }
    %result = tt.load %local_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %out_ptr, %result : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    return
  }
}
