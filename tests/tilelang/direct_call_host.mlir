// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s --implicit-check-not=unsupported

// CHECK-LABEL: def direct_call_host(
// CHECK: with T.Kernel(1, threads=8) as block_x:
// CHECK: T.alloc_shared((8,), T.float32)

module {
  func.func @direct_call_host(%out: memref<8xf32>) {
    %out_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
    func.call @direct_call_host_block(%out_ptr) : (!tt.ptr<f32>) -> ()
    return
  }

  func.func @direct_call_host_block(%out: !tt.ptr<f32>) attributes {tile.extracted_block, tile.source_func = @direct_call_host} {
    %shared = tt.make_ptr {tile.alloc_shape = array<i64: 8>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %idx = tt.make_range 0 to 8 : tensor<8xindex>
    %one = arith.constant 1.000000e+00 : f32
    %value = tt.splat %one : f32 -> tensor<8xf32>
    %shared_ptr = tt.addptr %shared, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %shared_ptr, %value : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    %loaded = tt.load %shared_ptr : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %out_ptr, %loaded : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    return
  }
}
