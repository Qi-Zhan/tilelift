module {
  func.func @launch_hecbench_master_geglu_vec_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c2_i64 = arith.constant 2 : i64
    %0 = arith.muli %arg2, %c2_i64 : i64
    %1 = arith.index_cast %0 : i64 to index
    affine.parallel (%arg3) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_geglu_vec_f32_block(%2, %3, %arg2) : (!tt.ptr<f32>, !tt.ptr<f32>, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_geglu_vec_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 160>, tile.block_threads = 160 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_geglu_vec_f32} {
    %c5120 = arith.constant 5120 : index
    %c2 = arith.constant 2 : index
    %c2560 = arith.constant 2560 : index
    %c1280 = arith.constant 1280 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0.707106769 : f32
    %cst_1 = arith.constant 5.000000e-01 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_range 0 to 160 : tensor<160xindex>
    %3 = tt.expand_dims %2, 1 : tensor<160xindex> -> tensor<160x1xindex>
    %4 = tt.broadcast %3 : tensor<160x1xindex> -> tensor<160x2xindex>
    %5 = tt.expand_dims %4, 1 : tensor<160x2xindex> -> tensor<160x1x2xindex>
    %6 = tt.broadcast %5 : tensor<160x1x2xindex> -> tensor<160x8x2xindex>
    %7 = tt.splat %c8 : index -> tensor<160x8x2xindex>
    %8 = arith.muli %6, %7 : tensor<160x8x2xindex>
    %9 = tt.make_range 0 to 8 : tensor<8xindex>
    %10 = tt.expand_dims %9, 1 : tensor<8xindex> -> tensor<8x1xindex>
    %11 = tt.broadcast %10 : tensor<8x1xindex> -> tensor<8x2xindex>
    %12 = tt.expand_dims %11, 0 : tensor<8x2xindex> -> tensor<1x8x2xindex>
    %13 = tt.broadcast %12 : tensor<1x8x2xindex> -> tensor<160x8x2xindex>
    %14 = arith.addi %8, %13 : tensor<160x8x2xindex>
    %15 = tt.make_range 0 to 2 : tensor<2xindex>
    %16 = tt.expand_dims %15, 0 : tensor<2xindex> -> tensor<1x2xindex>
    %17 = tt.expand_dims %16, 0 : tensor<1x2xindex> -> tensor<1x1x2xindex>
    %18 = tt.broadcast %17 : tensor<1x1x2xindex> -> tensor<160x8x2xindex>
    %19 = tt.splat %c1280 : index -> tensor<160x8x2xindex>
    %20 = arith.muli %18, %19 : tensor<160x8x2xindex>
    %21 = arith.addi %14, %20 : tensor<160x8x2xindex>
    %22 = tt.splat %1 : index -> tensor<160x8x2xindex>
    %23 = tt.splat %c2560 : index -> tensor<160x8x2xindex>
    %24 = arith.muli %22, %23 : tensor<160x8x2xindex>
    %25 = arith.addi %21, %24 : tensor<160x8x2xindex>
    %26 = tt.addptr %arg0, %25 : !tt.ptr<f32>, tensor<160x8x2xindex> -> tensor<160x8x2x!tt.ptr<f32>>
    %27 = arith.addi %13, %8 : tensor<160x8x2xindex>
    %28 = arith.addi %27, %20 : tensor<160x8x2xindex>
    %29 = arith.addi %28, %24 : tensor<160x8x2xindex>
    %30 = tt.splat %c2 : index -> tensor<160x8x2xindex>
    %31 = arith.divsi %22, %30 : tensor<160x8x2xindex>
    %32 = tt.splat %c5120 : index -> tensor<160x8x2xindex>
    %33 = arith.muli %31, %32 : tensor<160x8x2xindex>
    %34 = arith.addi %29, %33 : tensor<160x8x2xindex>
    %35 = tt.addptr %arg1, %34 : !tt.ptr<f32>, tensor<160x8x2xindex> -> tensor<160x8x2x!tt.ptr<f32>>
    %36 = tt.load %35 : tensor<160x8x2x!tt.ptr<f32>> -> tensor<160x8x2xf32>
    %37 = arith.addi %34, %32 : tensor<160x8x2xindex>
    %38 = tt.addptr %arg1, %37 : !tt.ptr<f32>, tensor<160x8x2xindex> -> tensor<160x8x2x!tt.ptr<f32>>
    %39 = tt.load %38 : tensor<160x8x2x!tt.ptr<f32>> -> tensor<160x8x2xf32>
    %40 = tt.splat %cst_1 : f32 -> tensor<160x8x2xf32>
    %41 = arith.mulf %39, %40 : tensor<160x8x2xf32>
    %42 = tt.splat %cst_0 : f32 -> tensor<160x8x2xf32>
    %43 = arith.mulf %39, %42 : tensor<160x8x2xf32>
    %44 = math.erf %43 : tensor<160x8x2xf32>
    %45 = tt.splat %cst : f32 -> tensor<160x8x2xf32>
    %46 = arith.addf %44, %45 : tensor<160x8x2xf32>
    %47 = arith.mulf %41, %46 : tensor<160x8x2xf32>
    %48 = arith.mulf %36, %47 : tensor<160x8x2xf32>
    tt.store %26, %48 : tensor<160x8x2x!tt.ptr<f32>>, tensor<160x8x2xf32>
    return
  }
}
