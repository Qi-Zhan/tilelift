module {
  func.func @launch_hecbench_master_store_kv_cache_128x2_u64_i32(%arg0: memref<?xi64>, %arg1: memref<?xi64>, %arg2: memref<?xi32>, %arg3: i64, %arg4: memref<?xi64>, %arg5: memref<?xi64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c7_i64 = arith.constant 7 : i64
    %c8_i64 = arith.constant 8 : i64
    %0 = arith.addi %arg3, %c7_i64 : i64
    %1 = arith.divsi %0, %c8_i64 : i64
    %2 = arith.index_cast %1 : i64 to index
    affine.parallel (%arg9) = (0) to (symbol(%2)) {
      %3 = tt.make_ptr {tile.source_arg = 0 : i32} : <i64>
      %4 = tt.make_ptr {tile.source_arg = 1 : i32} : <i64>
      %5 = tt.make_ptr {tile.source_arg = 2 : i32} : <i32>
      %6 = tt.make_ptr {tile.source_arg = 4 : i32} : <i64>
      %7 = tt.make_ptr {tile.source_arg = 5 : i32} : <i64>
      func.call @launch_hecbench_master_store_kv_cache_128x2_u64_i32_block(%3, %4, %5, %arg3, %6, %7, %arg6, %arg7, %arg8) : (!tt.ptr<i64>, !tt.ptr<i64>, !tt.ptr<i32>, i64, !tt.ptr<i64>, !tt.ptr<i64>, i64, i64, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_store_kv_cache_128x2_u64_i32_block(%arg0: !tt.ptr<i64>, %arg1: !tt.ptr<i64>, %arg2: !tt.ptr<i32>, %arg3: i64, %arg4: !tt.ptr<i64>, %arg5: !tt.ptr<i64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_store_kv_cache_128x2_u64_i32} {
    %true = arith.constant true
    %c32_i32 = arith.constant 32 : i32
    %c16_i32 = arith.constant 16 : i32
    %c256_i32 = arith.constant 256 : i32
    %c16_i64 = arith.constant 16 : i64
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %arg3 : i64 to index
    %2 = arith.index_cast %arg8 : i64 to index
    %3 = arith.muli %0, %c256_i32 : i32
    %4 = tt.make_range 0 to 256 : tensor<256xindex>
    %5 = arith.index_cast %4 : tensor<256xindex> to tensor<256xi32>
    %6 = tt.splat %3 : i32 -> tensor<256xi32>
    %7 = arith.addi %6, %5 : tensor<256xi32>
    %8 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %9 = arith.divsi %7, %8 : tensor<256xi32>
    %10 = arith.index_cast %9 : tensor<256xi32> to tensor<256xindex>
    %11 = tt.splat %1 : index -> tensor<256xindex>
    %12 = arith.cmpi slt, %10, %11 : tensor<256xindex>
    %13 = arith.remsi %7, %8 : tensor<256xi32>
    %14 = tt.splat %c16_i32 : i32 -> tensor<256xi32>
    %15 = arith.cmpi slt, %13, %14 : tensor<256xi32>
    %16 = arith.remsi %13, %14 : tensor<256xi32>
    %17 = arith.extsi %9 : tensor<256xi32> to tensor<256xi64>
    %18 = tt.splat %arg7 : i64 -> tensor<256xi64>
    %19 = arith.muli %17, %18 : tensor<256xi64>
    %20 = arith.index_cast %19 : tensor<256xi64> to tensor<256xindex>
    %21 = arith.extsi %16 : tensor<256xi32> to tensor<256xi64>
    %22 = tt.addptr %arg2, %10 : !tt.ptr<i32>, tensor<256xindex> -> tensor<256x!tt.ptr<i32>>
    %23 = tt.load %22 mask %12 : tensor<256xi1> : tensor<256x!tt.ptr<i32>> -> tensor<256xi32>
    %24 = arith.extsi %23 : tensor<256xi32> to tensor<256xi64>
    %25 = tt.splat %arg6 : i64 -> tensor<256xi64>
    %26 = arith.muli %24, %25 : tensor<256xi64>
    %27 = arith.index_cast %26 : tensor<256xi64> to tensor<256xindex>
    affine.for %arg9 = 0 to %2 {
      %28 = arith.index_cast %arg9 : index to i64
      %29 = arith.muli %28, %c16_i64 : i64
      %30 = tt.splat %29 : i64 -> tensor<256xi64>
      %31 = arith.addi %21, %30 : tensor<256xi64>
      %32 = arith.index_cast %31 : tensor<256xi64> to tensor<256xindex>
      %33 = arith.addi %20, %32 : tensor<256xindex>
      %34 = arith.addi %27, %32 : tensor<256xindex>
      %35 = arith.andi %12, %15 : tensor<256xi1>
      %36 = tt.addptr %arg4, %33 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
      %37 = tt.load %36 mask %35 : tensor<256xi1> : tensor<256x!tt.ptr<i64>> -> tensor<256xi64>
      %38 = tt.addptr %arg0, %34 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
      tt.store %38, %37 mask %35 : tensor<256xi1> : tensor<256x!tt.ptr<i64>>, tensor<256xi64>
      %39 = tt.splat %true : i1 -> tensor<256xi1>
      %40 = arith.xori %15, %39 : tensor<256xi1>
      %41 = arith.andi %12, %40 : tensor<256xi1>
      %42 = tt.addptr %arg5, %33 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
      %43 = tt.load %42 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<i64>> -> tensor<256xi64>
      %44 = tt.addptr %arg1, %34 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
      tt.store %44, %43 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<i64>>, tensor<256xi64>
    }
    return
  }
}
