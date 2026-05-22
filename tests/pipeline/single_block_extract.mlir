// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-extract-block{root=launch_single_block})' | %FileCheck %s --implicit-check-not=gpu_kernel.block

// CHECK-LABEL: func.func @launch_single_block
// CHECK: call @launch_single_block_block
// CHECK-LABEL: func.func @launch_single_block_block
// CHECK-SAME: tile.block_shape = array<i64: 4>
// CHECK-SAME: tile.block_threads = 4
// CHECK-SAME: tile.extracted_block
// CHECK: affine.parallel
// CHECK: affine.store

module {
  func.func @launch_single_block(%out: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1.000000e+00 : f32
    "polygeist.noop"(%c0, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
    affine.parallel (%tid) = (0) to (4) {
      "polygeist.noop"(%tid, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
      affine.store %one, %out[%tid] : memref<?xf32>
    }
    return
  }
}
