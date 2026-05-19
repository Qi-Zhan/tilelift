// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @singleton_masked_scalar_store
// CHECK-NOT: tile.alloca
// CHECK-NOT: tt.load
// CHECK: %[[VALUE:.*]] = arith.constant 4.200000e+00 : f32
// CHECK: tt.store {{.*}}, %[[VALUE]] : !tt.ptr<f32>, f32
// CHECK: return

module {
  func.func @singleton_masked_scalar_store(%out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %c0 = arith.constant 0 : index
    %value = arith.constant 4.200000e+00 : f32
    %c0s = tt.splat %c0 : index -> tensor<4xindex>
    %mask = arith.cmpi eq, %idx, %c0s : tensor<4xindex>
    %local_scalar = tt.addptr %local, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %local_tile = tt.splat %local_scalar : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %tile_value = tt.splat %value : f32 -> tensor<4xf32>
    tt.store %local_tile, %tile_value mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    %loaded = tt.load %local_scalar : !tt.ptr<f32> -> f32
    tt.store %out, %loaded : !tt.ptr<f32>, f32
    return
  }
}
