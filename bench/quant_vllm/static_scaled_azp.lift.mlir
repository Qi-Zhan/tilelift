module {
  func.func @launch_hecbench_master_quant_vllm_static_scaled_azp_f32(%arg0: memref<?xf32>, %arg1: memref<?xi8>, %arg2: i32, %arg3: i32, %arg4: f32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <i8>
      func.call @launch_hecbench_master_quant_vllm_static_scaled_azp_f32_block(%1, %2, %arg2, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<i8>, i32, i32, f32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_quant_vllm_static_scaled_azp_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i8>, %arg2: i32, %arg3: i32, %arg4: f32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_quant_vllm_static_scaled_azp_f32} {
    %c5137 = arith.constant 5137 : index
    %c1024 = arith.constant 1024 : index
    %c6160 = arith.constant 6160 : index
    %c-1 = arith.constant -1 : index
    %c-2147483648_i32 = arith.constant -2147483648 : i32
    %c2147483647_i32 = arith.constant 2147483647 : i32
    %cst = arith.constant 2.14748365E+9 : f32
    %cst_0 = arith.constant -2.14748365E+9 : f32
    %c-128_i32 = arith.constant -128 : i32
    %c127_i32 = arith.constant 127 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_range 0 to 1024 : tensor<1024xindex>
    affine.for %arg6 = 0 to 6 {
      %3 = tt.splat %c-1 : index -> tensor<1024xindex>
      %4 = arith.muli %2, %3 : tensor<1024xindex>
      %5 = tt.splat %c6160 : index -> tensor<1024xindex>
      %6 = arith.addi %4, %5 : tensor<1024xindex>
      %7 = tt.splat %c1024 : index -> tensor<1024xindex>
      %8 = arith.divsi %6, %7 : tensor<1024xindex>
      %9 = tt.splat %arg6 : index -> tensor<1024xindex>
      %10 = arith.cmpi slt, %9, %8 : tensor<1024xindex>
      %11 = arith.muli %arg6, %c1024 : index
      %12 = tt.splat %11 : index -> tensor<1024xindex>
      %13 = arith.addi %2, %12 : tensor<1024xindex>
      %14 = arith.muli %1, %c5137 : index
      %15 = tt.splat %14 : index -> tensor<1024xindex>
      %16 = arith.addi %13, %15 : tensor<1024xindex>
      %17 = tt.addptr %arg0, %16 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      %18 = tt.load %17 mask %10 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %19 = tt.splat %arg4 : f32 -> tensor<1024xf32>
      %20 = arith.divf %18, %19 : tensor<1024xf32>
      %21 = math.roundeven %20 : tensor<1024xf32>
      %22 = tt.splat %cst : f32 -> tensor<1024xf32>
      %23 = arith.cmpf oge, %21, %22 : tensor<1024xf32>
      %24 = tt.splat %cst_0 : f32 -> tensor<1024xf32>
      %25 = arith.cmpf ole, %21, %24 : tensor<1024xf32>
      %26 = arith.fptosi %21 : tensor<1024xf32> to tensor<1024xi32>
      %27 = tt.splat %c-2147483648_i32 : i32 -> tensor<1024xi32>
      %28 = arith.select %25, %27, %26 : tensor<1024xi1>, tensor<1024xi32>
      %29 = tt.splat %c2147483647_i32 : i32 -> tensor<1024xi32>
      %30 = arith.select %23, %29, %28 : tensor<1024xi1>, tensor<1024xi32>
      %31 = tt.splat %arg5 : i32 -> tensor<1024xi32>
      %32 = arith.addi %30, %31 : tensor<1024xi32>
      %33 = tt.splat %c-128_i32 : i32 -> tensor<1024xi32>
      %34 = arith.cmpi slt, %32, %33 : tensor<1024xi32>
      %35 = arith.select %34, %33, %32 : tensor<1024xi1>, tensor<1024xi32>
      %36 = tt.splat %c127_i32 : i32 -> tensor<1024xi32>
      %37 = arith.cmpi sgt, %35, %36 : tensor<1024xi32>
      %38 = arith.select %37, %36, %35 : tensor<1024xi1>, tensor<1024xi32>
      %39 = arith.trunci %38 : tensor<1024xi32> to tensor<1024xi8>
      %40 = tt.addptr %arg1, %16 : !tt.ptr<i8>, tensor<1024xindex> -> tensor<1024x!tt.ptr<i8>>
      tt.store %40, %39 mask %10 : tensor<1024xi1> : tensor<1024x!tt.ptr<i8>>, tensor<1024xi8>
    }
    return
  }
}
