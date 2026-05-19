// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @preserve_store_for_promoted_loop_local_load
// CHECK: %[[LOCAL:.*]] = tt.make_ptr
// CHECK-SAME: tile.alloca
// CHECK: %[[LOCAL_PTR:.*]] = tt.addptr %[[LOCAL]]
// CHECK: tt.store %[[LOCAL_PTR]]
// CHECK: affine.for
// CHECK: tt.load {{.*}} : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>

module {
  func.func @preserve_store_for_promoted_loop_local_load(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 16>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 8 : tensor<8xindex>
    %in_ptr = tt.addptr %in, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    %raw = tt.load %in_ptr : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
    %one = arith.constant 1.000000e+00 : f32
    %one_splat = tt.splat %one : f32 -> tensor<8xf32>
    %value = arith.addf %raw, %one_splat : tensor<8xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %local_ptr, %value : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    affine.for %i = 0 to 1 {
      %shift = arith.constant 1 : index
      %shift_splat = tt.splat %shift : index -> tensor<8xindex>
      %load_idx = arith.addi %idx, %shift_splat : tensor<8xindex>
      %load_ptr = tt.addptr %local, %load_idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
      %loaded = tt.load %load_ptr : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
      %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
      tt.store %out_ptr, %loaded : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    }
    return
  }
}
