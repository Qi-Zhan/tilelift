// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @masked_local_store_load_forward
// CHECK-NOT: tt.make_ptr
// CHECK-NOT: tt.load
// CHECK: %[[SUM:.*]] = arith.addf
// CHECK: tt.store {{.*}}, %[[SUM]] mask
// CHECK: return

module {
  func.func @masked_local_store_load_forward(%out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %c3 = arith.constant 3 : index
    %one = arith.constant 1.000000e+00 : f32
    %two = arith.constant 2.000000e+00 : f32
    %limit = tt.splat %c3 : index -> tensor<4xindex>
    %mask = arith.cmpi slt, %idx, %limit : tensor<4xindex>
    %lhs = tt.splat %one : f32 -> tensor<4xf32>
    %rhs = tt.splat %two : f32 -> tensor<4xf32>
    %sum = arith.addf %lhs, %rhs : tensor<4xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %sum mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    %loaded = tt.load %local_ptr mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %out_ptr, %loaded mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    return
  }
}
