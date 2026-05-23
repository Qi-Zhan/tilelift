module {
  func.func @launch_hecbench_master_geglu_vec_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c2_i64 = arith.constant 2 : i64
    %c5_i64 = arith.constant 5 : i64
    %0 = arith.muli %arg2, %c5_i64 : i64
    %1 = arith.divsi %0, %c2_i64 : i64
    %2 = arith.index_cast %1 : i64 to index
    affine.parallel (%arg3) = (0) to (symbol(%2)) {
      %3 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_geglu_vec_f32_block(%3, %4, %arg2) : (!tt.ptr<f32>, !tt.ptr<f32>, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_geglu_vec_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 128>, tile.block_threads = 128 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_geglu_vec_f32} {
    %c5120 = arith.constant 5120 : index
    %c5 = arith.constant 5 : index
    %c2 = arith.constant 2 : index
    %c2048 = arith.constant 2048 : index
    %c1024 = arith.constant 1024 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0.707106769 : f32
    %cst_1 = arith.constant 5.000000e-01 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_range 0 to 128 : tensor<128xindex>
    %3 = tt.expand_dims %2, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %4 = tt.broadcast %3 : tensor<128x1xindex> -> tensor<128x2xindex>
    %5 = tt.expand_dims %4, 1 : tensor<128x2xindex> -> tensor<128x1x2xindex>
    %6 = tt.broadcast %5 : tensor<128x1x2xindex> -> tensor<128x8x2xindex>
    %7 = tt.splat %c8 : index -> tensor<128x8x2xindex>
    %8 = arith.muli %6, %7 : tensor<128x8x2xindex>
    %9 = tt.make_range 0 to 2 : tensor<2xindex>
    %10 = tt.expand_dims %9, 0 : tensor<2xindex> -> tensor<1x2xindex>
    %11 = tt.expand_dims %10, 0 : tensor<1x2xindex> -> tensor<1x1x2xindex>
    %12 = tt.broadcast %11 : tensor<1x1x2xindex> -> tensor<128x8x2xindex>
    %13 = tt.splat %c1024 : index -> tensor<128x8x2xindex>
    %14 = arith.muli %12, %13 : tensor<128x8x2xindex>
    %15 = arith.addi %8, %14 : tensor<128x8x2xindex>
    %16 = tt.make_range 0 to 8 : tensor<8xindex>
    %17 = tt.expand_dims %16, 1 : tensor<8xindex> -> tensor<8x1xindex>
    %18 = tt.broadcast %17 : tensor<8x1xindex> -> tensor<8x2xindex>
    %19 = tt.expand_dims %18, 0 : tensor<8x2xindex> -> tensor<1x8x2xindex>
    %20 = tt.broadcast %19 : tensor<1x8x2xindex> -> tensor<128x8x2xindex>
    %21 = arith.addi %15, %20 : tensor<128x8x2xindex>
    %22 = tt.splat %1 : index -> tensor<128x8x2xindex>
    %23 = tt.splat %c2048 : index -> tensor<128x8x2xindex>
    %24 = arith.muli %22, %23 : tensor<128x8x2xindex>
    %25 = arith.addi %21, %24 : tensor<128x8x2xindex>
    %26 = tt.addptr %arg0, %25 : !tt.ptr<f32>, tensor<128x8x2xindex> -> tensor<128x8x2x!tt.ptr<f32>>
    %27 = arith.addi %20, %8 : tensor<128x8x2xindex>
    %28 = arith.addi %27, %14 : tensor<128x8x2xindex>
    %29 = arith.addi %28, %24 : tensor<128x8x2xindex>
    %30 = tt.splat %c2 : index -> tensor<128x8x2xindex>
    %31 = arith.muli %22, %30 : tensor<128x8x2xindex>
    %32 = arith.addi %12, %31 : tensor<128x8x2xindex>
    %33 = tt.splat %c5 : index -> tensor<128x8x2xindex>
    %34 = arith.divsi %32, %33 : tensor<128x8x2xindex>
    %35 = tt.splat %c5120 : index -> tensor<128x8x2xindex>
    %36 = arith.muli %34, %35 : tensor<128x8x2xindex>
    %37 = arith.addi %29, %36 : tensor<128x8x2xindex>
    %38 = tt.addptr %arg1, %37 : !tt.ptr<f32>, tensor<128x8x2xindex> -> tensor<128x8x2x!tt.ptr<f32>>
    %39 = tt.load %38 : tensor<128x8x2x!tt.ptr<f32>> -> tensor<128x8x2xf32>
    %40 = arith.addi %37, %35 : tensor<128x8x2xindex>
    %41 = tt.addptr %arg1, %40 : !tt.ptr<f32>, tensor<128x8x2xindex> -> tensor<128x8x2x!tt.ptr<f32>>
    %42 = tt.load %41 : tensor<128x8x2x!tt.ptr<f32>> -> tensor<128x8x2xf32>
    %43 = tt.splat %cst_1 : f32 -> tensor<128x8x2xf32>
    %44 = arith.mulf %42, %43 : tensor<128x8x2xf32>
    %45 = tt.splat %cst_0 : f32 -> tensor<128x8x2xf32>
    %46 = arith.mulf %42, %45 : tensor<128x8x2xf32>
    %47 = math.erf %46 : tensor<128x8x2xf32>
    %48 = tt.splat %cst : f32 -> tensor<128x8x2xf32>
    %49 = arith.addf %47, %48 : tensor<128x8x2xf32>
    %50 = arith.mulf %44, %49 : tensor<128x8x2xf32>
    %51 = arith.mulf %39, %50 : tensor<128x8x2xf32>
    tt.store %26, %51 : tensor<128x8x2x!tt.ptr<f32>>, tensor<128x8x2xf32>
    return
  }
}
