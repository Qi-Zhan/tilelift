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
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c12288 = arith.constant 12288 : index
    %c4096 = arith.constant 4096 : index
    %c4 = arith.constant 4 : index
    %c12288_i64 = arith.constant 12288 : i64
    %c3072_i32 = arith.constant 3072 : i32
    %c1024 = arith.constant 1024 : index
    %c4_i64 = arith.constant 4 : i64
    %c3_i64 = arith.constant 3 : i64
    %c2_i64 = arith.constant 2 : i64
    %c1_i64 = arith.constant 1 : i64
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
      %11 = affine.for %arg5 = 0 to 4 iter_args(%arg6 = %10) -> (tensor<1024xf32>) {
        %33 = arith.index_cast %arg5 : index to i32
        %34 = arith.muli %33, %c3072_i32 : i32
        %35 = arith.extsi %34 : i32 to i64
        %36 = arith.addi %3, %35 : i64
        %37 = tt.splat %36 : i64 -> tensor<1024xi64>
        %38 = arith.addi %37, %9 : tensor<1024xi64>
        %39 = tt.splat %c4_i64 : i64 -> tensor<1024xi64>
        %40 = arith.muli %38, %39 : tensor<1024xi64>
        %41 = arith.index_cast %40 : tensor<1024xi64> to tensor<1024xindex>
        %42 = tt.addptr %arg1, %41 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
        %43 = tt.load %42 {cache = 2 : i32} : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
        %44 = arith.addf %arg6, %43 : tensor<1024xf32>
        affine.yield %44 : tensor<1024xf32>
      }
      %12 = affine.for %arg5 = 0 to 4 iter_args(%arg6 = %10) -> (tensor<1024xf32>) {
        %33 = arith.index_cast %arg5 : index to i32
        %34 = arith.muli %33, %c3072_i32 : i32
        %35 = arith.extsi %34 : i32 to i64
        %36 = arith.addi %3, %35 : i64
        %37 = tt.splat %36 : i64 -> tensor<1024xi64>
        %38 = arith.addi %37, %9 : tensor<1024xi64>
        %39 = tt.splat %c4_i64 : i64 -> tensor<1024xi64>
        %40 = arith.muli %38, %39 : tensor<1024xi64>
        %41 = tt.splat %c1_i64 : i64 -> tensor<1024xi64>
        %42 = arith.addi %40, %41 : tensor<1024xi64>
        %43 = arith.index_cast %42 : tensor<1024xi64> to tensor<1024xindex>
        %44 = tt.addptr %arg1, %43 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
        %45 = tt.load %44 {cache = 2 : i32} : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
        %46 = arith.addf %arg6, %45 : tensor<1024xf32>
        affine.yield %46 : tensor<1024xf32>
      }
      %13 = affine.for %arg5 = 0 to 4 iter_args(%arg6 = %10) -> (tensor<1024xf32>) {
        %33 = arith.index_cast %arg5 : index to i32
        %34 = arith.muli %33, %c3072_i32 : i32
        %35 = arith.extsi %34 : i32 to i64
        %36 = arith.addi %3, %35 : i64
        %37 = tt.splat %36 : i64 -> tensor<1024xi64>
        %38 = arith.addi %37, %9 : tensor<1024xi64>
        %39 = tt.splat %c4_i64 : i64 -> tensor<1024xi64>
        %40 = arith.muli %38, %39 : tensor<1024xi64>
        %41 = tt.splat %c2_i64 : i64 -> tensor<1024xi64>
        %42 = arith.addi %40, %41 : tensor<1024xi64>
        %43 = arith.index_cast %42 : tensor<1024xi64> to tensor<1024xindex>
        %44 = tt.addptr %arg1, %43 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
        %45 = tt.load %44 {cache = 2 : i32} : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
        %46 = arith.addf %arg6, %45 : tensor<1024xf32>
        affine.yield %46 : tensor<1024xf32>
      }
      %14 = affine.for %arg5 = 0 to 4 iter_args(%arg6 = %10) -> (tensor<1024xf32>) {
        %33 = arith.index_cast %arg5 : index to i32
        %34 = arith.muli %33, %c3072_i32 : i32
        %35 = arith.extsi %34 : i32 to i64
        %36 = arith.addi %3, %35 : i64
        %37 = tt.splat %36 : i64 -> tensor<1024xi64>
        %38 = arith.addi %37, %9 : tensor<1024xi64>
        %39 = tt.splat %c4_i64 : i64 -> tensor<1024xi64>
        %40 = arith.muli %38, %39 : tensor<1024xi64>
        %41 = tt.splat %c3_i64 : i64 -> tensor<1024xi64>
        %42 = arith.addi %40, %41 : tensor<1024xi64>
        %43 = arith.index_cast %42 : tensor<1024xi64> to tensor<1024xindex>
        %44 = tt.addptr %arg1, %43 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
        %45 = tt.load %44 {cache = 2 : i32} : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
        %46 = arith.addf %arg6, %45 : tensor<1024xf32>
        affine.yield %46 : tensor<1024xf32>
      }
      %15 = tt.splat %c4 : index -> tensor<1024xindex>
      %16 = arith.muli %4, %15 : tensor<1024xindex>
      %17 = arith.muli %arg4, %c4096 : index
      %18 = tt.splat %17 : index -> tensor<1024xindex>
      %19 = arith.addi %16, %18 : tensor<1024xindex>
      %20 = arith.muli %1, %c12288 : index
      %21 = tt.splat %20 : index -> tensor<1024xindex>
      %22 = arith.addi %19, %21 : tensor<1024xindex>
      %23 = tt.addptr %arg0, %22 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      tt.store %23, %11 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
      %24 = tt.splat %c1 : index -> tensor<1024xindex>
      %25 = arith.addi %22, %24 : tensor<1024xindex>
      %26 = tt.addptr %arg0, %25 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      tt.store %26, %12 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
      %27 = tt.splat %c2 : index -> tensor<1024xindex>
      %28 = arith.addi %22, %27 : tensor<1024xindex>
      %29 = tt.addptr %arg0, %28 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      tt.store %29, %13 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
      %30 = tt.splat %c3 : index -> tensor<1024xindex>
      %31 = arith.addi %22, %30 : tensor<1024xindex>
      %32 = tt.addptr %arg0, %31 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      tt.store %32, %14 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    }
    return
  }
}
