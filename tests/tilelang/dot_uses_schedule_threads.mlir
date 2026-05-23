// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s --implicit-check-not=unsupported

// CHECK-LABEL: def dot_uses_schedule_threads(
// CHECK: with T.Kernel(1, threads=32) as block_x:
// CHECK: T.gemm(

module {
  func.func @dot_uses_schedule_threads() {
    affine.parallel (%block) = (0) to (1) {
      func.call @dot_uses_schedule_threads_block() : () -> ()
    }
    return
  }

  func.func @dot_uses_schedule_threads_block() attributes {tile.block_shape = array<i64: 32, 32>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @dot_uses_schedule_threads} {
    %idx = tt.make_range 0 to 32 : tensor<32xindex>
    %zero = arith.constant 0.000000e+00 : f32
    %a = tt.splat %zero : f32 -> tensor<32x32xf32>
    %b = tt.splat %zero : f32 -> tensor<32x32xf32>
    %c = tt.splat %zero : f32 -> tensor<32x32xf32>
    %d = tt.dot %a, %b, %c : tensor<32x32xf32>, tensor<32x32xf32>, tensor<32x32xf32> -> tensor<32x32xf32>
    return
  }
}
