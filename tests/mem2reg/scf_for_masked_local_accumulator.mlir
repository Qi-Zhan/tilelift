// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s

// CHECK-LABEL: func.func @scf_for_masked_local_accumulator
// CHECK-NOT: tile.alloca
// CHECK: scf.for {{.*}} iter_args
// CHECK: arith.select
// CHECK-NOT: tt.load
// CHECK-NOT: tt.store {{.*}}%{{.*}}local
// CHECK: tt.store
// CHECK: return

module {
  func.func @scf_for_masked_local_accumulator(%out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4>, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.000000e+00 : f32
    %one = arith.constant 1.000000e+00 : f32
    %limit = tt.splat %c2 : index -> tensor<4xindex>
    %mask = arith.cmpi slt, %idx, %limit : tensor<4xindex>
    %init = tt.splat %zero : f32 -> tensor<4xf32>
    %step = tt.splat %one : f32 -> tensor<4xf32>
    %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %local_ptr, %init : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    scf.for %i = %c0 to %c3 step %c1 {
      %old = tt.load %local_ptr mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
      %next = arith.addf %old, %step : tensor<4xf32>
      tt.store %local_ptr, %next mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    }
    %result = tt.load %local_ptr mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>> -> tensor<4xf32>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<4xindex> -> tensor<4x!tt.ptr<f32>>
    tt.store %out_ptr, %result mask %mask : tensor<4xi1> : tensor<4x!tt.ptr<f32>>, tensor<4xf32>
    return
  }
}
