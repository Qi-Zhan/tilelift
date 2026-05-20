// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK-LABEL: def nonlinear_gather_load_serial
// CHECK: T.alloc_fragment((8,), T.int32)
// CHECK: for i0 in T.Parallel(8):
// CHECK: {{v[0-9]+}}[i0] = {{.*}}T.cast({{v[0-9]+}}[i0], T.int32)
// CHECK: T.alloc_fragment((8,), T.float32)
// CHECK: for i0 in T.Parallel(8):
// CHECK: arg1[{{v[0-9]+}}[i0]]

module {
  func.func @nonlinear_gather_load_serial(%out: memref<8xf32>, %data: memref<?xf32>, %indices: memref<8xi64>) {
    affine.parallel (%block) = (0) to (1) {
      %out_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %data_ptr = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %idx_ptr = tt.make_ptr {tile.source_arg = 2 : i32} : <i64>
      func.call @nonlinear_gather_load_serial_block(%out_ptr, %data_ptr, %idx_ptr) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<i64>) -> ()
    }
    return
  }

  func.func @nonlinear_gather_load_serial_block(%out: !tt.ptr<f32>, %data: !tt.ptr<f32>, %indices: !tt.ptr<i64>) attributes {tile.extracted_block, tile.source_func = @nonlinear_gather_load_serial} {
    %lane = tt.make_range 0 to 8 : tensor<8xindex>
    %idx_ptr = tt.addptr %indices, %lane : !tt.ptr<i64>, tensor<8xindex> -> tensor<8x!tt.ptr<i64>>
    %idx64 = tt.load %idx_ptr : tensor<8x!tt.ptr<i64>> -> tensor<8xi64>
    %idx = arith.index_cast %idx64 : tensor<8xi64> to tensor<8xindex>
    %stride = arith.constant 16 : index
    %stride_splat = tt.splat %stride : index -> tensor<8xindex>
    %base = arith.muli %idx, %stride_splat : tensor<8xindex>
    %offset = arith.addi %base, %lane : tensor<8xindex>
    %data_ptr_lane = tt.addptr %data, %offset : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    %value = tt.load %data_ptr_lane : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
    %out_ptr_lane = tt.addptr %out, %lane : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %out_ptr_lane, %value : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    return
  }
}
