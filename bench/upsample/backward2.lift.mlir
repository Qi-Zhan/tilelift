module {
  func.func @launch_hecbench_master_upsample_backward2(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c15_i32 = arith.constant 15 : i32
    %c16_i32 = arith.constant 16 : i32
    %0 = arith.addi %arg5, %c15_i32 : i32
    %1 = arith.divsi %0, %c16_i32 : i32
    %2 = arith.addi %arg4, %c15_i32 : i32
    %3 = arith.divsi %2, %c16_i32 : i32
    %4 = arith.muli %arg2, %arg3 : i32
    %5 = arith.index_cast %1 : i32 to index
    %6 = arith.index_cast %3 : i32 to index
    %7 = arith.index_cast %4 : i32 to index
    affine.parallel (%arg6, %arg7, %arg8) = (0, 0, 0) to (symbol(%5), symbol(%6), symbol(%7)) {
      %8 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %9 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_upsample_backward2_block(%8, %9, %arg2, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_upsample_backward2_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 16, 16>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_upsample_backward2} {
    %c15 = arith.constant 15 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = tt.get_program_id z : i32
    %3 = tt.make_range 0 to 256 : tensor<256xindex>
    %4 = tt.splat %c15 : index -> tensor<256xindex>
    %5 = arith.andi %3, %4 : tensor<256xindex>
    %6 = arith.index_cast %0 : i32 to index
    %7 = arith.muli %6, %c16 : index
    %8 = tt.splat %7 : index -> tensor<256xindex>
    %9 = arith.addi %5, %8 : tensor<256xindex>
    %10 = tt.splat %c4 : index -> tensor<256xindex>
    %11 = arith.shrui %3, %10 : tensor<256xindex>
    %12 = arith.index_cast %1 : i32 to index
    %13 = arith.muli %12, %c16 : index
    %14 = tt.splat %13 : index -> tensor<256xindex>
    %15 = arith.addi %11, %14 : tensor<256xindex>
    %16 = arith.index_cast %arg5 : i32 to index
    %17 = tt.splat %16 : index -> tensor<256xindex>
    %18 = arith.muli %15, %17 : tensor<256xindex>
    %19 = arith.addi %9, %18 : tensor<256xindex>
    %20 = arith.index_cast %2 : i32 to index
    %21 = arith.index_cast %arg4 : i32 to index
    %22 = arith.muli %20, %21 : index
    %23 = arith.muli %22, %16 : index
    %24 = tt.splat %23 : index -> tensor<256xindex>
    %25 = arith.addi %19, %24 : tensor<256xindex>
    %26 = tt.addptr %arg0, %25 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %27 = tt.splat %c2 : index -> tensor<256xindex>
    %28 = arith.muli %5, %27 : tensor<256xindex>
    %29 = arith.muli %6, %c32 : index
    %30 = tt.splat %29 : index -> tensor<256xindex>
    %31 = arith.addi %28, %30 : tensor<256xindex>
    %32 = arith.muli %11, %10 : tensor<256xindex>
    %33 = arith.muli %12, %c64 : index
    %34 = tt.splat %33 : index -> tensor<256xindex>
    %35 = arith.addi %32, %34 : tensor<256xindex>
    %36 = arith.muli %35, %17 : tensor<256xindex>
    %37 = arith.addi %31, %36 : tensor<256xindex>
    %38 = arith.muli %23, %c4 : index
    %39 = tt.splat %38 : index -> tensor<256xindex>
    %40 = arith.addi %37, %39 : tensor<256xindex>
    %41 = tt.addptr %arg1, %40 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %42 = arith.cmpi slt, %9, %17 : tensor<256xindex>
    %43 = tt.splat %21 : index -> tensor<256xindex>
    %44 = arith.cmpi slt, %15, %43 : tensor<256xindex>
    %45 = arith.andi %42, %44 : tensor<256xi1>
    %46 = tt.load %41 mask %45 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %47 = tt.splat %c1 : index -> tensor<256xindex>
    %48 = arith.addi %40, %47 : tensor<256xindex>
    %49 = tt.addptr %arg1, %48 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %50 = tt.load %49 mask %45 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %51 = arith.addf %46, %50 : tensor<256xf32>
    %52 = arith.muli %16, %c2 : index
    %53 = tt.splat %52 : index -> tensor<256xindex>
    %54 = arith.addi %28, %53 : tensor<256xindex>
    %55 = arith.addi %54, %30 : tensor<256xindex>
    %56 = arith.addi %55, %36 : tensor<256xindex>
    %57 = arith.addi %56, %39 : tensor<256xindex>
    %58 = tt.addptr %arg1, %57 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %59 = tt.load %58 mask %45 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %60 = arith.addf %51, %59 : tensor<256xf32>
    %61 = arith.addi %57, %47 : tensor<256xindex>
    %62 = tt.addptr %arg1, %61 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %63 = tt.load %62 mask %45 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %64 = arith.addf %60, %63 : tensor<256xf32>
    tt.store %26, %64 mask %45 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
