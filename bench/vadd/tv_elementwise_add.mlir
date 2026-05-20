module {
  func.func @launch_hecbench_master_vadd_tv_elementwise_add(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c16_i32 = arith.constant 16 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.divsi %arg4, %c256_i32 : i32
    %1 = arith.divsi %arg3, %c16_i32 : i32
    %2 = arith.index_cast %0 : i32 to index
    %3 = arith.index_cast %1 : i32 to index
    %4 = arith.index_cast %arg4 : i32 to index
    affine.parallel (%block_x, %block_y) = (0, 0) to (symbol(%2), symbol(%3)) {
      "polygeist.noop"(%block_x, %block_y, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%lane, %warp) = (0, 0) to (32, 4) {
        "polygeist.noop"(%lane, %warp, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %vm = 0 to 4 {
          affine.for %i = 0 to 8 {
            %5 = affine.load %arg0[%i + %lane * 8 + %block_x * 256 + (%vm + %warp * 4 + %block_y * 16) * symbol(%4)] : memref<?xf16>
            %6 = affine.load %arg1[%i + %lane * 8 + %block_x * 256 + (%vm + %warp * 4 + %block_y * 16) * symbol(%4)] : memref<?xf16>
            %7 = arith.addf %5, %6 : f16
            affine.store %7, %arg2[%i + %lane * 8 + %block_x * 256 + (%vm + %warp * 4 + %block_y * 16) * symbol(%4)] : memref<?xf16>
          }
        }
      }
    }
    return
  }
}
