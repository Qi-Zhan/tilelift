// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @local_mem2reg
// CHECK-NOT: tt.make_ptr
// CHECK: %[[IN:.*]] = tt.load
// CHECK-NOT: tt.load
// CHECK: tt.store {{.*}}, %[[IN]]
// CHECK-NOT: tt.store
// CHECK: return

module {
  func.func @local_mem2reg(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %in_ptr = tt.addptr %in, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    %value = tt.load %in_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %value : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    %loaded = tt.load %local_ptr : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %out_ptr, %loaded : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    return
  }
}
