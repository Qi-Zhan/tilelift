module {
  func.func @launch_hecbench_master_store_kv_cache_128x2_u64_i32(%arg0: memref<?xi64>, %arg1: memref<?xi64>, %arg2: memref<?xi32>, %arg3: i64, %arg4: memref<?xi64>, %arg5: memref<?xi64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c7_i64 = arith.constant 7 : i64
    %c8_i64 = arith.constant 8 : i64
    %c16_i64 = arith.constant 16 : i64
    %c32_i64 = arith.constant 32 : i64
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c16_i32 = arith.constant 16 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = arith.addi %arg3, %c7_i64 : i64
    %1 = arith.divsi %0, %c8_i64 : i64
    %2 = arith.index_cast %1 : i64 to index
    %3 = arith.index_cast %arg3 : i64 to index
    %4 = arith.index_cast %arg8 : i64 to index
    affine.parallel (%arg9) = (0) to (symbol(%2)) {
      "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %5 = arith.index_cast %arg9 : index to i32
      %6 = arith.muli %5, %c256_i32 : i32
      affine.parallel (%arg10) = (0) to (256) {
        "polygeist.noop"(%arg10, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %7 = arith.index_cast %arg10 : index to i32
        %8 = arith.addi %6, %7 : i32
        %9 = arith.divsi %8, %c32_i32 : i32
        %10 = arith.index_cast %9 : i32 to index
        %11 = arith.cmpi slt, %10, %3 : index
        scf.if %11 {
          %12 = arith.remsi %8, %c32_i32 : i32
          %13 = arith.cmpi slt, %12, %c16_i32 : i32
          %14 = arith.remsi %12, %c16_i32 : i32
          %15 = arith.extsi %9 : i32 to i64
          %16 = arith.muli %15, %arg7 : i64
          %17 = arith.index_cast %16 : i64 to index
          %18 = arith.extsi %14 : i32 to i64
          %19 = memref.load %arg2[%10] : memref<?xi32>
          %20 = arith.extsi %19 : i32 to i64
          %21 = arith.muli %20, %arg6 : i64
          %22 = arith.index_cast %21 : i64 to index
          affine.for %arg11 = 0 to %4 {
            %23 = arith.index_cast %arg11 : index to i64
            %24 = arith.muli %23, %c16_i64 : i64
            %25 = arith.addi %18, %24 : i64
            %26 = arith.index_cast %25 : i64 to index
            %27 = arith.addi %17, %26 : index
            %28 = arith.addi %22, %26 : index
            scf.if %13 {
              %29 = memref.load %arg4[%27] : memref<?xi64>
              memref.store %29, %arg0[%28] : memref<?xi64>
            } else {
              %29 = memref.load %arg5[%27] : memref<?xi64>
              memref.store %29, %arg1[%28] : memref<?xi64>
            }
          }
        }
      }
    }
    return
  }
}
