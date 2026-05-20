module {
  func.func @launch_hecbench_master_vadd_tv_elementwise_add(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c16_i32 = arith.constant 16 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.divsi %arg4, %c256_i32 : i32
    %1 = arith.divsi %arg3, %c16_i32 : i32
    %2 = arith.index_cast %0 : i32 to index
    %3 = arith.index_cast %1 : i32 to index
    affine.parallel (%arg5, %arg6) = (0, 0) to (symbol(%2), symbol(%3)) {
      %4 = tt.make_ptr {tile.source_arg = 0 : i32} : <f16>
      %5 = tt.make_ptr {tile.source_arg = 1 : i32} : <f16>
      %6 = tt.make_ptr {tile.source_arg = 2 : i32} : <f16>
      func.call @launch_hecbench_master_vadd_tv_elementwise_add_block(%4, %5, %6, %arg3, %arg4) : (!tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<f16>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_vadd_tv_elementwise_add_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 32, 4>, tile.block_threads = 128 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_vadd_tv_elementwise_add} {
    %c16 = arith.constant 16 : index
    %c4 = arith.constant 4 : index
    %c256 = arith.constant 256 : index
    %c8 = arith.constant 8 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg4 : i32 to index
    %5 = tt.make_range 0 to 32 : tensor<32xindex>
    %6 = tt.expand_dims %5, 1 : tensor<32xindex> -> tensor<32x1xindex>
    %7 = tt.broadcast %6 : tensor<32x1xindex> -> tensor<32x4xindex>
    %8 = tt.make_range 0 to 4 : tensor<4xindex>
    %9 = tt.expand_dims %8, 0 : tensor<4xindex> -> tensor<1x4xindex>
    %10 = tt.broadcast %9 : tensor<1x4xindex> -> tensor<32x4xindex>
    %11 = tt.make_range 0 to 8 : tensor<8xindex>
    %12 = tt.expand_dims %11, 1 : tensor<8xindex> -> tensor<8x1xindex>
    %13 = tt.broadcast %12 : tensor<8x1xindex> -> tensor<8x4xindex>
    %14 = tt.expand_dims %13, 0 : tensor<8x4xindex> -> tensor<1x8x4xindex>
    %15 = tt.expand_dims %14, 0 : tensor<1x8x4xindex> -> tensor<1x1x8x4xindex>
    %16 = tt.broadcast %15 : tensor<1x1x8x4xindex> -> tensor<32x4x8x4xindex>
    %17 = tt.expand_dims %7, 2 : tensor<32x4xindex> -> tensor<32x4x1xindex>
    %18 = tt.broadcast %17 : tensor<32x4x1xindex> -> tensor<32x4x4xindex>
    %19 = tt.expand_dims %18, 2 : tensor<32x4x4xindex> -> tensor<32x4x1x4xindex>
    %20 = tt.broadcast %19 : tensor<32x4x1x4xindex> -> tensor<32x4x8x4xindex>
    %21 = tt.splat %c8 : index -> tensor<32x4x8x4xindex>
    %22 = arith.muli %20, %21 : tensor<32x4x8x4xindex>
    %23 = arith.addi %16, %22 : tensor<32x4x8x4xindex>
    %24 = tt.splat %1 : index -> tensor<32x4x8x4xindex>
    %25 = tt.splat %c256 : index -> tensor<32x4x8x4xindex>
    %26 = arith.muli %24, %25 : tensor<32x4x8x4xindex>
    %27 = arith.addi %23, %26 : tensor<32x4x8x4xindex>
    %28 = tt.expand_dims %9, 0 : tensor<1x4xindex> -> tensor<1x1x4xindex>
    %29 = tt.expand_dims %28, 0 : tensor<1x1x4xindex> -> tensor<1x1x1x4xindex>
    %30 = tt.broadcast %29 : tensor<1x1x1x4xindex> -> tensor<32x4x8x4xindex>
    %31 = tt.expand_dims %10, 2 : tensor<32x4xindex> -> tensor<32x4x1xindex>
    %32 = tt.broadcast %31 : tensor<32x4x1xindex> -> tensor<32x4x4xindex>
    %33 = tt.expand_dims %32, 2 : tensor<32x4x4xindex> -> tensor<32x4x1x4xindex>
    %34 = tt.broadcast %33 : tensor<32x4x1x4xindex> -> tensor<32x4x8x4xindex>
    %35 = tt.splat %c4 : index -> tensor<32x4x8x4xindex>
    %36 = arith.muli %34, %35 : tensor<32x4x8x4xindex>
    %37 = arith.addi %30, %36 : tensor<32x4x8x4xindex>
    %38 = tt.splat %3 : index -> tensor<32x4x8x4xindex>
    %39 = tt.splat %c16 : index -> tensor<32x4x8x4xindex>
    %40 = arith.muli %38, %39 : tensor<32x4x8x4xindex>
    %41 = arith.addi %37, %40 : tensor<32x4x8x4xindex>
    %42 = tt.splat %4 : index -> tensor<32x4x8x4xindex>
    %43 = arith.muli %41, %42 : tensor<32x4x8x4xindex>
    %44 = arith.addi %27, %43 : tensor<32x4x8x4xindex>
    %45 = tt.addptr %arg2, %44 : !tt.ptr<f16>, tensor<32x4x8x4xindex> -> tensor<32x4x8x4x!tt.ptr<f16>>
    %46 = tt.addptr %arg0, %44 : !tt.ptr<f16>, tensor<32x4x8x4xindex> -> tensor<32x4x8x4x!tt.ptr<f16>>
    %47 = tt.load %46 : tensor<32x4x8x4x!tt.ptr<f16>> -> tensor<32x4x8x4xf16>
    %48 = tt.addptr %arg1, %44 : !tt.ptr<f16>, tensor<32x4x8x4xindex> -> tensor<32x4x8x4x!tt.ptr<f16>>
    %49 = tt.load %48 : tensor<32x4x8x4x!tt.ptr<f16>> -> tensor<32x4x8x4xf16>
    %50 = arith.addf %47, %49 : tensor<32x4x8x4xf16>
    tt.store %45, %50 : tensor<32x4x8x4x!tt.ptr<f16>>, tensor<32x4x8x4xf16>
    return
  }
}
