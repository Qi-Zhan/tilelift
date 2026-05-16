// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @masked_local_store_not_forwarded
// CHECK: tt.store {{.*}} mask
// CHECK: %[[LOAD:.*]] = tt.load {{.*}} mask
// CHECK: tt.store {{.*}}, %[[LOAD]] mask

module {
  func.func @masked_local_store_not_forwarded(%out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %c2 = arith.constant 2 : index
    %zero = arith.constant 0.000000e+00 : f32
    %two = tt.splat %c2 : index -> tensor<4xindex>
    %mask = arith.cmpi slt, %idx, %two : tensor<4xindex>
    %value = tt.splat %zero : f32 -> tensor<4xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %value mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    %loaded = tt.load %local_ptr mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %out_ptr, %loaded mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    return
  }
}
