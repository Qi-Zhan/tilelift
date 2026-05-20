// RUN: %tilelift-opt %s --tile-print-triton -o - | %FileCheck %s --implicit-check-not="unsupported for op"

// CHECK: @triton.autotune(
// CHECK: triton.Config({}, num_warps=4, num_stages=3)
// CHECK: triton.Config({}, num_warps=8, num_stages=4)
// CHECK: key=[]
// CHECK: @triton.jit
// CHECK: for {{v[0-9]+}} in range(
// CHECK: {{v[0-9]+}} = {{v[0-9]+}} + {{v[0-9]+}}
// CHECK: {{v[0-9]+}} = {{v[0-9]+}}

module {
  func.func @scf_for_iter_args() {
    affine.parallel (%block) = (0) to (1) {
      func.call @scf_for_iter_args_block() : () -> ()
    }
    return
  }

  func.func @scf_for_iter_args_block() attributes {tile.extracted_block, tile.source_func = @scf_for_iter_args} {
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.000000e+00 : f32
    %one = arith.constant 1.000000e+00 : f32
    %init = tt.splat %zero : f32 -> tensor<4xf32>
    %step = tt.splat %one : f32 -> tensor<4xf32>
    %result = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %init) -> (tensor<4xf32>) {
      %next = arith.addf %acc, %step : tensor<4xf32>
      scf.yield %next : tensor<4xf32>
    }
    return
  }
}
