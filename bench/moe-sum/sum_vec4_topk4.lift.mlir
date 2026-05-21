module {
  func.func @launch_hecbench_master_moe_sum_vec4_topk4_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_moe_sum_vec4_topk4_f32_block(%1, %2, %arg2, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_moe_sum_vec4_topk4_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_moe_sum_vec4_topk4_f32} {
    %c12288 = arith.constant 12288 : index
    %c4096 = arith.constant 4096 : index
    %c4 = arith.constant 4 : index
    %c12288_i64 = arith.constant 12288 : i64
    %c3072_i32 = arith.constant 3072 : i32
    %c1024 = arith.constant 1024 : index
    %c4_i64 = arith.constant 4 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.extui %0 : i32 to i64
    %3 = arith.muli %2, %c12288_i64 : i64
    %4 = tt.make_range 0 to 1024 : tensor<1024xindex>
    affine.for %arg4 = 0 to 3 {
      %5 = arith.muli %arg4, %c1024 : index
      %6 = tt.splat %5 : index -> tensor<1024xindex>
      %7 = arith.addi %4, %6 : tensor<1024xindex>
      %8 = arith.index_cast %7 : tensor<1024xindex> to tensor<1024xi32>
      %9 = arith.extsi %8 : tensor<1024xi32> to tensor<1024xi64>
      %10 = tt.splat %cst : f32 -> tensor<1024xf32>
      %11 = tt.splat %c4 : index -> tensor<1024xindex>
      %12 = arith.muli %4, %11 : tensor<1024xindex>
      %13 = arith.muli %arg4, %c4096 : index
      %14 = tt.splat %13 : index -> tensor<1024xindex>
      %15 = arith.addi %12, %14 : tensor<1024xindex>
      %16 = arith.muli %1, %c12288 : index
      %17 = tt.splat %16 : index -> tensor<1024xindex>
      %18 = arith.addi %15, %17 : tensor<1024xindex>
      %19 = tt.expand_dims %10, 1 : tensor<1024xf32> -> tensor<1024x1xf32>
      %20 = tt.broadcast %19 : tensor<1024x1xf32> -> tensor<1024x4xf32>
      %21 = affine.for %arg5 = 0 to 4 iter_args(%arg6 = %20) -> (tensor<1024x4xf32>) {
        %29 = arith.index_cast %arg5 : index to i32
        %30 = arith.muli %29, %c3072_i32 : i32
        %31 = arith.extsi %30 : i32 to i64
        %32 = arith.addi %3, %31 : i64
        %33 = tt.splat %32 : i64 -> tensor<1024xi64>
        %34 = arith.addi %33, %9 : tensor<1024xi64>
        %35 = tt.splat %c4_i64 : i64 -> tensor<1024xi64>
        %36 = arith.muli %34, %35 : tensor<1024xi64>
        %37 = arith.index_cast %36 : tensor<1024xi64> to tensor<1024xindex>
        %38 = tt.expand_dims %37, 1 : tensor<1024xindex> -> tensor<1024x1xindex>
        %39 = tt.broadcast %38 : tensor<1024x1xindex> -> tensor<1024x4xindex>
        %40 = tt.make_range 0 to 4 : tensor<4xindex>
        %41 = tt.expand_dims %40, 0 : tensor<4xindex> -> tensor<1x4xindex>
        %42 = tt.broadcast %41 : tensor<1x4xindex> -> tensor<1024x4xindex>
        %43 = arith.addi %39, %42 : tensor<1024x4xindex>
        %44 = tt.addptr %arg1, %43 : !tt.ptr<f32>, tensor<1024x4xindex> -> tensor<1024x4x!tt.ptr<f32>>
        %45 = tt.load %44 {cache = 2 : i32} : tensor<1024x4x!tt.ptr<f32>> -> tensor<1024x4xf32>
        %46 = arith.addf %arg6, %45 : tensor<1024x4xf32>
        affine.yield %46 : tensor<1024x4xf32>
      }
      %22 = tt.expand_dims %18, 1 : tensor<1024xindex> -> tensor<1024x1xindex>
      %23 = tt.broadcast %22 : tensor<1024x1xindex> -> tensor<1024x4xindex>
      %24 = tt.make_range 0 to 4 : tensor<4xindex>
      %25 = tt.expand_dims %24, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %26 = tt.broadcast %25 : tensor<1x4xindex> -> tensor<1024x4xindex>
      %27 = arith.addi %23, %26 : tensor<1024x4xindex>
      %28 = tt.addptr %arg0, %27 : !tt.ptr<f32>, tensor<1024x4xindex> -> tensor<1024x4x!tt.ptr<f32>>
      tt.store %28, %21 : tensor<1024x4x!tt.ptr<f32>>, tensor<1024x4xf32>
    }
    return
  }
}
