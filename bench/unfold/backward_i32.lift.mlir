module {
  func.func @launch_hecbench_master_unfold_backward_i32(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: memref<?xi64>, %arg3: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %0 = arith.addi %arg3, %c255_i64 : i64
    %1 = arith.divsi %0, %c256_i64 : i64
    %2 = arith.trunci %1 : i64 to i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%3)) {
      %4 = tt.make_ptr {tile.source_arg = 0 : i32} : <i32>
      %5 = tt.make_ptr {tile.source_arg = 1 : i32} : <i32>
      %6 = tt.make_ptr {tile.source_arg = 2 : i32} : <i64>
      func.call @launch_hecbench_master_unfold_backward_i32_block(%4, %5, %6, %arg3) : (!tt.ptr<i32>, !tt.ptr<i32>, !tt.ptr<i64>, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_unfold_backward_i32_block(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<i64>, %arg3: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 64>, tile.block_threads = 64 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_unfold_backward_i32} {
    %c64 = arith.constant 64 : index
    %c256 = arith.constant 256 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i64 to index
    %3 = tt.make_range 0 to 64 : tensor<64xindex>
    affine.for %arg4 = 0 to 4 {
      %4 = arith.muli %1, %c256 : index
      %5 = tt.splat %4 : index -> tensor<64xindex>
      %6 = arith.addi %3, %5 : tensor<64xindex>
      %7 = arith.muli %arg4, %c64 : index
      %8 = tt.splat %7 : index -> tensor<64xindex>
      %9 = arith.addi %6, %8 : tensor<64xindex>
      %10 = tt.splat %2 : index -> tensor<64xindex>
      %11 = arith.cmpi slt, %9, %10 : tensor<64xindex>
      %12 = tt.addptr %arg1, %9 : !tt.ptr<i32>, tensor<64xindex> -> tensor<64x!tt.ptr<i32>>
      %13 = tt.load %12 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<i32>> -> tensor<64xi32>
      %14 = tt.addptr %arg0, %9 : !tt.ptr<i32>, tensor<64xindex> -> tensor<64x!tt.ptr<i32>>
      %15 = tt.load %14 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<i32>> -> tensor<64xi32>
      %16 = arith.addi %15, %13 : tensor<64xi32>
      tt.store %14, %16 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    }
    return
  }
}
