// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @masked_singleton_local_store
// CHECK-NOT: tile.alloca
// CHECK-NOT: tt.load
// CHECK-NOT: tt.store {{.*}}%{{.*}}local
// CHECK: tt.store {{.*}}%{{.*}} : !tt.ptr<f32>, f32
// CHECK: return

module {
  func.func @masked_singleton_local_store(%out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %c0 = arith.constant 0 : index
    %zero = tt.splat %c0 : index -> tensor<4xindex>
    %mask = arith.cmpi eq, %idx, %zero : tensor<4xindex>
    %one = arith.constant 1.000000e+00 : f32
    %value = tt.splat %one : f32 -> tensor<4xf32>
    %local_ptr = tt.splat %local : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %value mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    %loaded = tt.load %local : !tt.ptr<f32> -> f32
    tt.store %out, %loaded : !tt.ptr<f32>, f32
    return
  }
}
