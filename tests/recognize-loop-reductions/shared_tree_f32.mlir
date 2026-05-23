// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-recognize-loop-reductions)' | %FileCheck %s --implicit-check-not=scf.for --implicit-check-not=tt.load --implicit-check-not=tt.store

// CHECK-LABEL: func.func @shared_tree_f32
// CHECK: tt.reduce {{.*}} axis = 0 attributes {tilelift.reduce.scope = "block"} {
// CHECK: arith.addf {{.*}} : f32
// CHECK: tt.reduce.return {{.*}} : f32
// CHECK: return {{.*}} : f32
func.func @shared_tree_f32(%input: tensor<8xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %c0_i32 = arith.constant 0 : i32
  %c1 = arith.constant 1 : index
  %c2_i32 = arith.constant 2 : i32
  %c3 = arith.constant 3 : index
  %c4_i32 = arith.constant 4 : i32
  %idx = tt.make_range 0 to 8 : tensor<8xindex>
  %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 8>, tile.ptr_id = 0 : i64} : <f32>
  %stride_slot = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64>, tile.ptr_id = 1 : i64} : <i32>
  %local_ptr = tt.addptr %local, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  %stride_ptr = tt.addptr %stride_slot, %c0 : !tt.ptr<i32>, index -> !tt.ptr<i32>
  tt.store %local_ptr, %input : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  tt.store %stride_ptr, %c4_i32 : !tt.ptr<i32>, i32
  scf.for %i = %c0 to %c3 step %c1 {
    %stride_i32 = tt.load %stride_ptr : !tt.ptr<i32> -> i32
    %stride = arith.index_cast %stride_i32 : i32 to index
    %stride_splat = tt.splat %stride : index -> tensor<8xindex>
    %mask = arith.cmpi slt, %idx, %stride_splat : tensor<8xindex>
    %lhs = tt.load %local_ptr mask %mask : tensor<8xi1> : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
    %shifted_index = arith.addi %idx, %stride_splat : tensor<8xindex>
    %shifted_ptr = tt.addptr %local, %shifted_index : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    %rhs = tt.load %shifted_ptr mask %mask : tensor<8xi1> : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
    %next = arith.addf %lhs, %rhs : tensor<8xf32>
    tt.store %local_ptr, %next mask %mask : tensor<8xi1> : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    %stride_reload = tt.load %stride_ptr : !tt.ptr<i32> -> i32
    %next_stride = arith.divsi %stride_reload, %c2_i32 : i32
    tt.store %stride_ptr, %next_stride : !tt.ptr<i32>, i32
  }
  %zero_ptr = tt.addptr %local, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
  %out = tt.load %zero_ptr : !tt.ptr<f32> -> f32
  return %out : f32
}
