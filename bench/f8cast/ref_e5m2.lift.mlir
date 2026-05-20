module {
  func.func @launch_hecbench_master_f8cast_ref_e5m2_f32_u8(%arg0: memref<?xi8>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %0 = arith.addi %arg2, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.parallel (%arg3) = (0) to (symbol(%2)) {
      %3 = tt.make_ptr {tile.source_arg = 0 : i32} : <i8>
      %4 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_f8cast_ref_e5m2_f32_u8_block(%3, %4, %arg2) : (!tt.ptr<i8>, !tt.ptr<f32>, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_f8cast_ref_e5m2_f32_u8_block(%arg0: !tt.ptr<i8>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_f8cast_ref_e5m2_f32_u8} {
    %cst = arith.constant 1.280000e+02 : f32
    %c256 = arith.constant 256 : index
    %c-938475521_i32 = arith.constant -938475521 : i32
    %c24_i32 = arith.constant 24 : i32
    %c1_i32 = arith.constant 1 : i32
    %c21_i32 = arith.constant 21 : i32
    %c-2147483648_i32 = arith.constant -2147483648 : i32
    %c-1124073472_i32 = arith.constant -1124073472 : i32
    %c947912704_i32 = arith.constant 947912704 : i32
    %c124_i8 = arith.constant 124 : i8
    %c127_i8 = arith.constant 127 : i8
    %c2139095040_i32 = arith.constant 2139095040 : i32
    %c1199570944_i32 = arith.constant 1199570944 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg2 : i32 to index
    %3 = tt.make_range 0 to 256 : tensor<256xindex>
    %4 = arith.muli %1, %c256 : index
    %5 = tt.splat %4 : index -> tensor<256xindex>
    %6 = arith.addi %3, %5 : tensor<256xindex>
    %7 = tt.splat %2 : index -> tensor<256xindex>
    %8 = arith.cmpi slt, %6, %7 : tensor<256xindex>
    %9 = tt.addptr %arg1, %6 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %10 = tt.load %9 mask %8 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %11 = arith.bitcast %10 : tensor<256xf32> to tensor<256xi32>
    %12 = tt.splat %c-2147483648_i32 : i32 -> tensor<256xi32>
    %13 = arith.andi %11, %12 : tensor<256xi32>
    %14 = arith.xori %11, %13 : tensor<256xi32>
    %15 = tt.splat %c1199570944_i32 : i32 -> tensor<256xi32>
    %16 = arith.cmpi sge, %14, %15 : tensor<256xi32>
    %17 = tt.splat %c2139095040_i32 : i32 -> tensor<256xi32>
    %18 = arith.cmpi sgt, %14, %17 : tensor<256xi32>
    %19 = tt.splat %c127_i8 : i8 -> tensor<256xi8>
    %20 = tt.splat %c124_i8 : i8 -> tensor<256xi8>
    %21 = arith.select %18, %19, %20 : tensor<256xi1>, tensor<256xi8>
    %22 = tt.splat %c947912704_i32 : i32 -> tensor<256xi32>
    %23 = arith.cmpi slt, %14, %22 : tensor<256xi32>
    %24 = arith.bitcast %14 : tensor<256xi32> to tensor<256xf32>
    %25 = tt.splat %cst : f32 -> tensor<256xf32>
    %26 = arith.addf %24, %25 : tensor<256xf32>
    %27 = arith.bitcast %26 : tensor<256xf32> to tensor<256xi32>
    %28 = tt.splat %c-1124073472_i32 : i32 -> tensor<256xi32>
    %29 = arith.addi %27, %28 : tensor<256xi32>
    %30 = arith.trunci %29 : tensor<256xi32> to tensor<256xi8>
    %31 = tt.splat %c21_i32 : i32 -> tensor<256xi32>
    %32 = arith.shrsi %14, %31 : tensor<256xi32>
    %33 = tt.splat %c1_i32 : i32 -> tensor<256xi32>
    %34 = arith.andi %32, %33 : tensor<256xi32>
    %35 = tt.splat %c-938475521_i32 : i32 -> tensor<256xi32>
    %36 = arith.addi %14, %35 : tensor<256xi32>
    %37 = arith.addi %36, %34 : tensor<256xi32>
    %38 = arith.shrsi %37, %31 : tensor<256xi32>
    %39 = arith.trunci %38 : tensor<256xi32> to tensor<256xi8>
    %40 = arith.select %23, %30, %39 : tensor<256xi1>, tensor<256xi8>
    %41 = arith.select %16, %21, %40 : tensor<256xi1>, tensor<256xi8>
    %42 = tt.splat %c24_i32 : i32 -> tensor<256xi32>
    %43 = arith.shrui %13, %42 : tensor<256xi32>
    %44 = arith.trunci %43 : tensor<256xi32> to tensor<256xi8>
    %45 = arith.ori %41, %44 : tensor<256xi8>
    %46 = tt.addptr %arg0, %6 : !tt.ptr<i8>, tensor<256xindex> -> tensor<256x!tt.ptr<i8>>
    tt.store %46, %45 mask %8 : tensor<256xi1> : tensor<256x!tt.ptr<i8>>, tensor<256xi8>
    return
  }
}
