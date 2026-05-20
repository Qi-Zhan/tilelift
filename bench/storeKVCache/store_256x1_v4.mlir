#set = affine_set<(d0, d1)[s0] : (-d0 floordiv 32 - d1 * 8 + s0 - 1 >= 0)>
module {
  func.func @launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32(%arg0: memref<?xi64>, %arg1: memref<?xi64>, %arg2: memref<?xi32>, %arg3: i64, %arg4: memref<?xi64>, %arg5: memref<?xi64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c7_i64 = arith.constant 7 : i64
    %c8_i64 = arith.constant 8 : i64
    %c4_i64 = arith.constant 4 : i64
    %c128_i64 = arith.constant 128 : i64
    %c32_i32 = arith.constant 32 : i32
    %c256_i32 = arith.constant 256 : i32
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
        affine.if #set(%arg10, %arg9)[%3] {
          %7 = arith.index_cast %arg10 : index to i32
          %8 = arith.addi %6, %7 : i32
          %9 = arith.divsi %8, %c32_i32 : i32
          %10 = arith.remsi %8, %c32_i32 : i32
          %11 = arith.extsi %9 : i32 to i64
          %12 = arith.muli %11, %arg7 : i64
          %13 = arith.index_cast %12 : i64 to index
          %14 = arith.index_cast %9 : i32 to index
          %15 = memref.load %arg2[%14] : memref<?xi32>
          %16 = arith.extsi %15 : i32 to i64
          %17 = arith.muli %16, %arg6 : i64
          %18 = arith.index_cast %17 : i64 to index
          %19 = arith.extsi %10 : i32 to i64
          %20 = arith.muli %19, %c4_i64 : i64
          affine.for %arg11 = 0 to %4 {
            %21 = arith.index_cast %arg11 : index to i64
            %22 = arith.muli %21, %c128_i64 : i64
            %23 = arith.addi %20, %22 : i64
            %24 = arith.index_cast %23 : i64 to index
            %25 = arith.addi %13, %24 : index
            %26 = arith.addi %18, %24 : index
            %27 = memref.load %arg4[%25] : memref<?xi64>
            memref.store %27, %arg0[%26] : memref<?xi64>
            %28 = arith.addi %25, %c1 : index
            %29 = arith.addi %26, %c1 : index
            %30 = memref.load %arg4[%28] : memref<?xi64>
            memref.store %30, %arg0[%29] : memref<?xi64>
            %31 = arith.addi %25, %c2 : index
            %32 = arith.addi %26, %c2 : index
            %33 = memref.load %arg4[%31] : memref<?xi64>
            memref.store %33, %arg0[%32] : memref<?xi64>
            %34 = arith.addi %25, %c3 : index
            %35 = arith.addi %26, %c3 : index
            %36 = memref.load %arg4[%34] : memref<?xi64>
            memref.store %36, %arg0[%35] : memref<?xi64>
            %37 = memref.load %arg5[%25] : memref<?xi64>
            memref.store %37, %arg1[%26] : memref<?xi64>
            %38 = memref.load %arg5[%28] : memref<?xi64>
            memref.store %38, %arg1[%29] : memref<?xi64>
            %39 = memref.load %arg5[%31] : memref<?xi64>
            memref.store %39, %arg1[%32] : memref<?xi64>
            %40 = memref.load %arg5[%34] : memref<?xi64>
            memref.store %40, %arg1[%35] : memref<?xi64>
          }
        }
      }
    }
    return
  }
}
