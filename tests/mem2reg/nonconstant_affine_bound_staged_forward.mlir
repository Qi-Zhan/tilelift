// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @nonconstant_affine_bound_staged_forward
// CHECK: affine.for
// CHECK: tt.load {{.*}} : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>

#ub = affine_map<()[s0] -> (s0)>

module {
  func.func @nonconstant_affine_bound_staged_forward(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: index) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 16>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 8 : tensor<8xindex>
    %in_ptr = tt.addptr %in, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    %value = tt.load %in_ptr : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %local_ptr, %value : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    affine.for %i = 0 to #ub()[%n] {
      %i_splat = tt.splat %i : index -> tensor<8xindex>
      %load_idx = arith.addi %idx, %i_splat : tensor<8xindex>
      %load_ptr = tt.addptr %local, %load_idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
      %loaded = tt.load %load_ptr : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
      %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
      tt.store %out_ptr, %loaded : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    }
    return
  }
}
