module {
  func.func @launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32(%arg0: memref<?xi64>, %arg1: memref<?xi64>, %arg2: memref<?xi32>, %arg3: i64, %arg4: memref<?xi64>, %arg5: memref<?xi64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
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
      func.call @launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32_block(%3, %4, %5, %arg3, %6, %7, %arg6, %arg7, %arg8) : (!tt.ptr<i64>, !tt.ptr<i64>, !tt.ptr<i32>, i64, !tt.ptr<i64>, !tt.ptr<i64>, i64, i64, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32_block(%arg0: !tt.ptr<i64>, %arg1: !tt.ptr<i64>, %arg2: !tt.ptr<i32>, %arg3: i64, %arg4: !tt.ptr<i64>, %arg5: !tt.ptr<i64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32} {
    %c0 = arith.constant 0 : index
    %c-8 = arith.constant -8 : index
    %c32 = arith.constant 32 : index
    %c-1 = arith.constant -1 : index
    %c256_i32 = arith.constant 256 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i64 = arith.constant 128 : i64
    %c4_i64 = arith.constant 4 : i64
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i64 to index
    %3 = arith.index_cast %arg8 : i64 to index
    %4 = arith.muli %0, %c256_i32 : i32
    %5 = tt.make_range 0 to 256 : tensor<256xindex>
    %6 = tt.splat %c-1 : index -> tensor<256xindex>
    %7 = arith.muli %5, %6 : tensor<256xindex>
    %8 = tt.splat %c32 : index -> tensor<256xindex>
    %9 = arith.divsi %7, %8 : tensor<256xindex>
    %10 = arith.muli %1, %c-8 : index
    %11 = tt.splat %10 : index -> tensor<256xindex>
    %12 = arith.addi %9, %11 : tensor<256xindex>
    %13 = tt.splat %2 : index -> tensor<256xindex>
    %14 = arith.addi %12, %13 : tensor<256xindex>
    %15 = arith.addi %14, %6 : tensor<256xindex>
    %16 = tt.splat %c0 : index -> tensor<256xindex>
    %17 = arith.cmpi sge, %15, %16 : tensor<256xindex>
    %18 = arith.index_cast %5 : tensor<256xindex> to tensor<256xi32>
    %19 = tt.splat %4 : i32 -> tensor<256xi32>
    %20 = arith.addi %19, %18 : tensor<256xi32>
    %21 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %22 = arith.divsi %20, %21 : tensor<256xi32>
    %23 = arith.remsi %20, %21 : tensor<256xi32>
    %24 = arith.extsi %22 : tensor<256xi32> to tensor<256xi64>
    %25 = tt.splat %arg7 : i64 -> tensor<256xi64>
    %26 = arith.muli %24, %25 : tensor<256xi64>
    %27 = arith.index_cast %26 : tensor<256xi64> to tensor<256xindex>
    %28 = arith.index_cast %22 : tensor<256xi32> to tensor<256xindex>
    %29 = tt.addptr %arg2, %28 : !tt.ptr<i32>, tensor<256xindex> -> tensor<256x!tt.ptr<i32>>
    %30 = tt.load %29 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<i32>> -> tensor<256xi32>
    %31 = arith.extsi %30 : tensor<256xi32> to tensor<256xi64>
    %32 = tt.splat %arg6 : i64 -> tensor<256xi64>
    %33 = arith.muli %31, %32 : tensor<256xi64>
    %34 = arith.index_cast %33 : tensor<256xi64> to tensor<256xindex>
    %35 = arith.extsi %23 : tensor<256xi32> to tensor<256xi64>
    %36 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
    %37 = arith.muli %35, %36 : tensor<256xi64>
    affine.for %arg9 = 0 to %3 {
      %38 = arith.index_cast %arg9 : index to i64
      %39 = arith.muli %38, %c128_i64 : i64
      %40 = tt.splat %39 : i64 -> tensor<256xi64>
      %41 = arith.addi %37, %40 : tensor<256xi64>
      %42 = arith.index_cast %41 : tensor<256xi64> to tensor<256xindex>
      %43 = arith.addi %27, %42 : tensor<256xindex>
      %44 = arith.addi %34, %42 : tensor<256xindex>
      %45 = tt.expand_dims %43, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %46 = tt.broadcast %45 : tensor<256x1xindex> -> tensor<256x4xindex>
      %47 = tt.make_range 0 to 4 : tensor<4xindex>
      %48 = tt.expand_dims %47, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %49 = tt.broadcast %48 : tensor<1x4xindex> -> tensor<256x4xindex>
      %50 = arith.addi %46, %49 : tensor<256x4xindex>
      %51 = tt.addptr %arg4, %50 : !tt.ptr<i64>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<i64>>
      %52 = tt.expand_dims %17, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %53 = tt.broadcast %52 : tensor<256x1xi1> -> tensor<256x4xi1>
      %54 = tt.load %51 mask %53 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<i64>> -> tensor<256x4xi64>
      %55 = tt.expand_dims %44, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %56 = tt.broadcast %55 : tensor<256x1xindex> -> tensor<256x4xindex>
      %57 = arith.addi %56, %49 : tensor<256x4xindex>
      %58 = tt.addptr %arg0, %57 : !tt.ptr<i64>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<i64>>
      tt.store %58, %54 mask %53 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<i64>>, tensor<256x4xi64>
      %59 = tt.addptr %arg5, %50 : !tt.ptr<i64>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<i64>>
      %60 = tt.load %59 mask %53 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<i64>> -> tensor<256x4xi64>
      %61 = tt.addptr %arg1, %57 : !tt.ptr<i64>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<i64>>
      tt.store %61, %60 mask %53 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<i64>>, tensor<256x4xi64>
    }
    return
  }
}
