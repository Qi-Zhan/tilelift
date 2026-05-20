#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 16 + s0 - 1 >= 0)>
module {
  func.func @launch_hecbench_master_upsample_backward2(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c15_i32 = arith.constant 15 : i32
    %c16_i32 = arith.constant 16 : i32
    %c0 = arith.constant 0 : index
    %0 = arith.addi %arg5, %c15_i32 : i32
    %1 = arith.divsi %0, %c16_i32 : i32
    %2 = arith.addi %arg4, %c15_i32 : i32
    %3 = arith.divsi %2, %c16_i32 : i32
    %4 = arith.muli %arg2, %arg3 : i32
    %5 = arith.index_cast %1 : i32 to index
    %6 = arith.index_cast %3 : i32 to index
    %7 = arith.index_cast %4 : i32 to index
    %8 = arith.index_cast %arg4 : i32 to index
    %9 = arith.index_cast %arg5 : i32 to index
    affine.parallel (%block_x, %block_y, %block_z) = (0, 0, 0) to (symbol(%5), symbol(%6), symbol(%7)) {
      "polygeist.noop"(%block_x, %block_y, %block_z) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread_x, %thread_y) = (0, 0) to (16, 16) {
        "polygeist.noop"(%thread_x, %thread_y, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%thread_x, %block_x)[%9] {
          affine.if #set(%thread_y, %block_y)[%8] {
            %10 = affine.load %arg1[%thread_x * 2 + %block_x * 32 + (%thread_y * 4 + %block_y * 64) * symbol(%9) + %block_z * symbol(%8) * symbol(%9) * 4] : memref<?xf32>
            %11 = affine.load %arg1[%thread_x * 2 + %block_x * 32 + 1 + (%thread_y * 4 + %block_y * 64) * symbol(%9) + %block_z * symbol(%8) * symbol(%9) * 4] : memref<?xf32>
            %12 = affine.load %arg1[%thread_x * 2 + %block_x * 32 + symbol(%9) * 2 + (%thread_y * 4 + %block_y * 64) * symbol(%9) + %block_z * symbol(%8) * symbol(%9) * 4] : memref<?xf32>
            %13 = affine.load %arg1[%thread_x * 2 + %block_x * 32 + symbol(%9) * 2 + 1 + (%thread_y * 4 + %block_y * 64) * symbol(%9) + %block_z * symbol(%8) * symbol(%9) * 4] : memref<?xf32>
            %14 = arith.addf %10, %11 : f32
            %15 = arith.addf %14, %12 : f32
            %16 = arith.addf %15, %13 : f32
            affine.store %16, %arg0[%thread_x + %block_x * 16 + (%thread_y + %block_y * 16) * symbol(%9) + %block_z * symbol(%8) * symbol(%9)] : memref<?xf32>
          }
        }
      }
    }
    return
  }
}
