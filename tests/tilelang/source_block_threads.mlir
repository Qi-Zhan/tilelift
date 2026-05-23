// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s --implicit-check-not=unsupported

// CHECK-LABEL: def source_block_threads(
// CHECK: with T.Kernel(1, threads=512) as block_x:

module {
  func.func @source_block_threads(%out: memref<512xf32>) {
    %out_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
    affine.parallel (%block) = (0) to (1) {
      func.call @source_block_threads_block(%out_ptr) : (!tt.ptr<f32>) -> ()
    }
    return
  }

  func.func @source_block_threads_block(%out: !tt.ptr<f32>) attributes {tile.block_shape = array<i64: 128, 4>, tile.block_threads = 512 : i64, tile.extracted_block, tile.source_func = @source_block_threads} {
    %idx = tt.make_range 0 to 128 : tensor<128xindex>
    %zero = arith.constant 0.000000e+00 : f32
    %value = tt.splat %zero : f32 -> tensor<128xf32>
    %ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %ptr, %value : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    return
  }
}
