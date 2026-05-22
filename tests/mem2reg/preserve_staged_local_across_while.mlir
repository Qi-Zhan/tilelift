// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @preserve_staged_local_across_while
// CHECK: %[[LOCAL:.*]] = tt.make_ptr
// CHECK: %[[LOCAL_PTR:.*]] = tt.addptr %[[LOCAL]]
// CHECK: tt.store %[[LOCAL_PTR]]
// CHECK: scf.while
// CHECK: tt.load %[[LOCAL_PTR]]
// CHECK: tt.store %[[LOCAL_PTR]]
// CHECK: tt.load %[[LOCAL_PTR]]

module {
  func.func @preserve_staged_local_across_while(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>, %cond: i1) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %in_ptr = tt.addptr %in, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    %tile = tt.load %in_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %tile : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    scf.while : () -> () {
      scf.condition(%cond)
    } do {
      %value = tt.load %local_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
      tt.store %local_ptr, %value : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
      scf.yield
    }
    %after = tt.load %local_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %out_ptr, %after : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    return
  }
}
