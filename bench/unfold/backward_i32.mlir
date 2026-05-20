#set = affine_set<(d0, d1, d2)[s0] : (-d0 - d1 * 64 - d2 * 256 + s0 - 1 >= 0)>
module {
  func.func @launch_hecbench_master_unfold_backward_i32(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: memref<?xi64>, %arg3: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg3 : i64 to index
    %1 = arith.addi %arg3, %c255_i64 : i64
    %2 = arith.divsi %1, %c256_i64 : i64
    %3 = arith.trunci %2 : i64 to i32
    %4 = arith.index_cast %3 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%4)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (64) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %elem = 0 to 4 {
          affine.if #set(%thread, %elem, %block)[%0] {
            %5 = affine.load %arg1[%thread + %elem * 64 + %block * 256] : memref<?xi32>
            %6 = affine.load %arg0[%thread + %elem * 64 + %block * 256] : memref<?xi32>
            %7 = arith.addi %6, %5 : i32
            affine.store %7, %arg0[%thread + %elem * 64 + %block * 256] : memref<?xi32>
          }
        }
      }
    }
    return
  }
}
