// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-mem2reg)' | %FileCheck %s --implicit-check-not=tt.make_ptr

// CHECK-LABEL: func.func @local_forward
// CHECK: %[[TILE:.*]] = tt.load
// CHECK: affine.for
// CHECK: tt.extract %[[TILE]]
// CHECK: tt.broadcast
// CHECK: tt.store
// CHECK: return

module {
  func.func @local_forward(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %local = tt.make_ptr {tile.alloca, tile.alloc_shape = array<i64: 4, 4>, tile.ptr_id = 0 : i64} : <f32>
    %c4 = arith.constant 4 : index
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %row = tt.expand_dims %idx, 1 : tensor<4xindex> -> tensor<4x1xindex>
    %d0 = tt.broadcast %row : tensor<4x1xindex> -> tensor<4x4xindex>
    %col = tt.expand_dims %idx, 0 : tensor<4xindex> -> tensor<1x4xindex>
    %d1 = tt.broadcast %col : tensor<1x4xindex> -> tensor<4x4xindex>
    %s4 = tt.splat %c4 : index -> tensor<4x4xindex>
    %d1x4 = arith.muli %d1, %s4 : tensor<4x4xindex>
    %store_offset = arith.addi %d0, %d1x4 : tensor<4x4xindex>
    %in_ptr = tt.addptr %in, %store_offset : !tt.ptr<f32>, tensor<4x4xindex> -> tensor<4x4x!tt.ptr<f32>>
    %tile = tt.load %in_ptr : tensor<4x4x!tt.ptr<f32>> -> tensor<4x4xf32>
    %local_ptr = tt.addptr %local, %store_offset : !tt.ptr<f32>, tensor<4x4xindex> -> tensor<4x4x!tt.ptr<f32>>
    tt.store %local_ptr, %tile : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xf32>
    affine.for %k = 0 to 4 {
      %ks = tt.splat %k : index -> tensor<4x4xindex>
      %kx4 = arith.muli %ks, %s4 : tensor<4x4xindex>
      %load_offset = arith.addi %d0, %kx4 : tensor<4x4xindex>
      %load_ptr = tt.addptr %local, %load_offset : !tt.ptr<f32>, tensor<4x4xindex> -> tensor<4x4x!tt.ptr<f32>>
      %value = tt.load %load_ptr : tensor<4x4x!tt.ptr<f32>> -> tensor<4x4xf32>
      %out_ptr = tt.addptr %out, %load_offset : !tt.ptr<f32>, tensor<4x4xindex> -> tensor<4x4x!tt.ptr<f32>>
      tt.store %out_ptr, %value : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xf32>
    }
    return
  }
}
