module {
  func.func @launch_hecbench_master_moe_sum_topk3_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_moe_sum_topk3_f32_block(%1, %2, %arg2, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_moe_sum_topk3_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_moe_sum_topk3_f32} {
    %c12288 = arith.constant 12288 : index
    %c36864_i64 = arith.constant 36864 : i64
    %c12288_i32 = arith.constant 12288 : i32
    %c1024 = arith.constant 1024 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.extui %0 : i32 to i64
    %3 = arith.muli %2, %c36864_i64 : i64
    %4 = tt.make_range 0 to 1024 : tensor<1024xindex>
    affine.for %arg4 = 0 to 12 {
      %5 = arith.muli %arg4, %c1024 : index
      %6 = tt.splat %5 : index -> tensor<1024xindex>
      %7 = arith.addi %4, %6 : tensor<1024xindex>
      %8 = arith.index_cast %7 : tensor<1024xindex> to tensor<1024xi32>
      %9 = arith.extsi %8 : tensor<1024xi32> to tensor<1024xi64>
      %10 = tt.splat %cst : f32 -> tensor<1024xf32>
      %11 = affine.for %arg5 = 0 to 3 iter_args(%arg6 = %10) -> (tensor<1024xf32>) {
        %16 = arith.index_cast %arg5 : index to i32
        %17 = arith.muli %16, %c12288_i32 : i32
        %18 = arith.extsi %17 : i32 to i64
        %19 = arith.addi %3, %18 : i64
        %20 = tt.splat %19 : i64 -> tensor<1024xi64>
        %21 = arith.addi %20, %9 : tensor<1024xi64>
        %22 = arith.index_cast %21 : tensor<1024xi64> to tensor<1024xindex>
        %23 = tt.addptr %arg1, %22 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
        %24 = tt.load %23 {cache = 2 : i32} : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
        %25 = arith.addf %arg6, %24 : tensor<1024xf32>
        affine.yield %25 : tensor<1024xf32>
      }
      %12 = arith.muli %1, %c12288 : index
      %13 = tt.splat %12 : index -> tensor<1024xindex>
      %14 = arith.addi %7, %13 : tensor<1024xindex>
      %15 = tt.addptr %arg0, %14 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      tt.store %15, %11 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    }
    return
  }
}
