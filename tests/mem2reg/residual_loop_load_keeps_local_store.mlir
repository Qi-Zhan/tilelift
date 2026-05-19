// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @residual_loop_load_keeps_local_store
// CHECK: %[[LOCAL:.*]] = tt.make_ptr
// CHECK: tt.store {{.*}}%[[LOCAL_PTR:.*]], {{.*}} : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
// CHECK: scf.for
// CHECK: tt.load {{.*}} : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
// CHECK: return

module {
  func.func @residual_loop_load_keeps_local_store(%out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 8>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.000000e+00 : f32
    %init = tt.splat %zero : f32 -> tensor<4xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %init : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    scf.for %i = %c0 to %c2 step %c1 {
      %is = tt.splat %i : index -> tensor<4xindex>
      %load_idx = arith.addi %idx, %is : tensor<4xindex>
      %load_ptr = tt.addptr %local, %load_idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
      %loaded = tt.load %load_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
      %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
      tt.store %out_ptr, %loaded : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    }
    return
  }
}
