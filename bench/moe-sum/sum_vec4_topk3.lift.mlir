module {
  func.func @launch_hecbench_master_moe_sum_vec4_topk3_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_moe_sum_vec4_topk3_f32_block(%1, %2, %arg2, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_moe_sum_vec4_topk3_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_moe_sum_vec4_topk3_f32} {
    %c3 = arith.constant 3 : index
    %c36864 = arith.constant 36864 : index
    %c12288 = arith.constant 12288 : index
    %c4096 = arith.constant 4096 : index
    %c4 = arith.constant 4 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_range 0 to 1024 : tensor<1024xindex>
    affine.for %arg4 = 0 to 3 {
      %3 = tt.splat %c4 : index -> tensor<1024xindex>
      %4 = arith.muli %2, %3 : tensor<1024xindex>
      %5 = arith.muli %arg4, %c4096 : index
      %6 = tt.splat %5 : index -> tensor<1024xindex>
      %7 = arith.addi %4, %6 : tensor<1024xindex>
      %8 = arith.muli %1, %c12288 : index
      %9 = tt.splat %8 : index -> tensor<1024xindex>
      %10 = arith.addi %7, %9 : tensor<1024xindex>
      %11 = tt.expand_dims %2, 1 : tensor<1024xindex> -> tensor<1024x1xindex>
      %12 = tt.expand_dims %11, 2 : tensor<1024x1xindex> -> tensor<1024x1x1xindex>
      %13 = tt.broadcast %12 : tensor<1024x1x1xindex> -> tensor<1024x4x4xindex>
      %14 = tt.splat %c4 : index -> tensor<1024x4x4xindex>
      %15 = arith.muli %13, %14 : tensor<1024x4x4xindex>
      %16 = tt.make_range 0 to 4 : tensor<4xindex>
      %17 = tt.expand_dims %16, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %18 = tt.expand_dims %17, 2 : tensor<1x4xindex> -> tensor<1x4x1xindex>
      %19 = tt.broadcast %18 : tensor<1x4x1xindex> -> tensor<1024x4x4xindex>
      %20 = arith.addi %15, %19 : tensor<1024x4x4xindex>
      %21 = tt.expand_dims %17, 1 : tensor<1x4xindex> -> tensor<1x1x4xindex>
      %22 = tt.broadcast %21 : tensor<1x1x4xindex> -> tensor<1024x4x4xindex>
      %23 = tt.splat %c12288 : index -> tensor<1024x4x4xindex>
      %24 = arith.muli %22, %23 : tensor<1024x4x4xindex>
      %25 = arith.addi %20, %24 : tensor<1024x4x4xindex>
      %26 = tt.splat %1 : index -> tensor<1024x4x4xindex>
      %27 = tt.splat %c36864 : index -> tensor<1024x4x4xindex>
      %28 = arith.muli %26, %27 : tensor<1024x4x4xindex>
      %29 = arith.addi %25, %28 : tensor<1024x4x4xindex>
      %30 = tt.splat %arg4 : index -> tensor<1024x4x4xindex>
      %31 = tt.splat %c4096 : index -> tensor<1024x4x4xindex>
      %32 = arith.muli %30, %31 : tensor<1024x4x4xindex>
      %33 = arith.addi %29, %32 : tensor<1024x4x4xindex>
      %34 = tt.addptr %arg1, %33 : !tt.ptr<f32>, tensor<1024x4x4xindex> -> tensor<1024x4x4x!tt.ptr<f32>>
      %35 = tt.splat %c3 : index -> tensor<1024x4x4xindex>
      %36 = arith.cmpi slt, %22, %35 : tensor<1024x4x4xindex>
      %37 = tt.splat %cst : f32 -> tensor<1024x4x4xf32>
      %38 = tt.load %34 mask %36 : tensor<1024x4x4xi1> other %37 : tensor<1024x4x4xf32> {cache = 2 : i32} : tensor<1024x4x4x!tt.ptr<f32>> -> tensor<1024x4x4xf32>
      %39 = arith.select %36, %38, %37 : tensor<1024x4x4xi1>, tensor<1024x4x4xf32>
      %40 = tt.reduce %39 axis = 2 {
      ^bb0(%arg5: f32, %arg6: f32):
        %46 = arith.addf %arg5, %arg6 : f32
        tt.reduce.return %46 : f32
      } : (tensor<1024x4x4xf32>) -> tensor<1024x4xf32>
      %41 = tt.expand_dims %10, 1 : tensor<1024xindex> -> tensor<1024x1xindex>
      %42 = tt.broadcast %41 : tensor<1024x1xindex> -> tensor<1024x4xindex>
      %43 = tt.broadcast %17 : tensor<1x4xindex> -> tensor<1024x4xindex>
      %44 = arith.addi %42, %43 : tensor<1024x4xindex>
      %45 = tt.addptr %arg0, %44 : !tt.ptr<f32>, tensor<1024x4xindex> -> tensor<1024x4x!tt.ptr<f32>>
      tt.store %45, %40 : tensor<1024x4x!tt.ptr<f32>>, tensor<1024x4xf32>
    }
    return
  }
}
