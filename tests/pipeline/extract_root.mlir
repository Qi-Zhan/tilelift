// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-pipeline{extract-root=launch_selected})' | %FileCheck %s --implicit-check-not=unused_wrapper_block

// CHECK-LABEL: func.func @launch_selected_block
// CHECK-SAME: tile.extracted_block

module {
  func.func @unused_wrapper(%arg0: memref<?xf32>, %arg1: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %ub = arith.index_cast %arg1 : i32 to index
    scf.parallel (%block) = (%c0) to (%ub) step (%c1) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      scf.parallel (%thread) = (%c0) to (%ub) step (%c1) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
      }
    }
    return
  }

  func.func @launch_selected(%arg0: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.parallel (%block) = (0) to (1) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (1) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %sum = arith.addi %arg0, %arg0 : i32
      }
    }
    return
  }
}
