module {
  func.func @launch_hecbench_master_upsample_forward2(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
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
      func.call @launch_hecbench_master_upsample_forward2_block(%8, %9, %arg2, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_upsample_forward2_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 16, 16>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_upsample_forward2} {
    %c64 = arith.constant 64 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = tt.get_program_id z : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg4 : i32 to index
    %7 = arith.index_cast %arg5 : i32 to index
    %8 = tt.make_range 0 to 16 : tensor<16xindex>
    %9 = tt.expand_dims %8, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %10 = tt.broadcast %9 : tensor<16x1xindex> -> tensor<16x16xindex>
    %11 = tt.expand_dims %8, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %12 = tt.broadcast %11 : tensor<1x16xindex> -> tensor<16x16xindex>
    %13 = arith.muli %1, %c16 : index
    %14 = tt.splat %13 : index -> tensor<16x16xindex>
    %15 = arith.addi %10, %14 : tensor<16x16xindex>
    %16 = tt.splat %7 : index -> tensor<16x16xindex>
    %17 = arith.cmpi slt, %15, %16 : tensor<16x16xindex>
    %18 = arith.muli %3, %c16 : index
    %19 = tt.splat %18 : index -> tensor<16x16xindex>
    %20 = arith.addi %12, %19 : tensor<16x16xindex>
    %21 = tt.splat %6 : index -> tensor<16x16xindex>
    %22 = arith.cmpi slt, %20, %21 : tensor<16x16xindex>
    %23 = arith.andi %17, %22 : tensor<16x16xi1>
    %24 = arith.muli %20, %16 : tensor<16x16xindex>
    %25 = arith.addi %15, %24 : tensor<16x16xindex>
    %26 = arith.muli %5, %6 : index
    %27 = arith.muli %26, %7 : index
    %28 = tt.splat %27 : index -> tensor<16x16xindex>
    %29 = arith.addi %25, %28 : tensor<16x16xindex>
    %30 = tt.addptr %arg1, %29 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %31 = tt.load %30 mask %23 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
    %32 = tt.splat %c2 : index -> tensor<16x16xindex>
    %33 = arith.muli %10, %32 : tensor<16x16xindex>
    %34 = arith.muli %1, %c32 : index
    %35 = tt.splat %34 : index -> tensor<16x16xindex>
    %36 = arith.addi %33, %35 : tensor<16x16xindex>
    %37 = tt.splat %c4 : index -> tensor<16x16xindex>
    %38 = arith.muli %12, %37 : tensor<16x16xindex>
    %39 = arith.muli %3, %c64 : index
    %40 = tt.splat %39 : index -> tensor<16x16xindex>
    %41 = arith.addi %38, %40 : tensor<16x16xindex>
    %42 = arith.muli %41, %16 : tensor<16x16xindex>
    %43 = arith.addi %36, %42 : tensor<16x16xindex>
    %44 = arith.muli %27, %c4 : index
    %45 = tt.splat %44 : index -> tensor<16x16xindex>
    %46 = arith.addi %43, %45 : tensor<16x16xindex>
    %47 = tt.expand_dims %31, 2 : tensor<16x16xf32> -> tensor<16x16x1xf32>
    %48 = tt.broadcast %47 : tensor<16x16x1xf32> -> tensor<16x16x2xf32>
    %49 = tt.expand_dims %46, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %50 = tt.broadcast %49 : tensor<16x16x1xindex> -> tensor<16x16x2xindex>
    %51 = tt.make_range 0 to 2 : tensor<2xindex>
    %52 = tt.expand_dims %51, 0 : tensor<2xindex> -> tensor<1x2xindex>
    %53 = tt.expand_dims %52, 0 : tensor<1x2xindex> -> tensor<1x1x2xindex>
    %54 = tt.broadcast %53 : tensor<1x1x2xindex> -> tensor<16x16x2xindex>
    %55 = arith.addi %50, %54 : tensor<16x16x2xindex>
    %56 = tt.addptr %arg0, %55 : !tt.ptr<f32>, tensor<16x16x2xindex> -> tensor<16x16x2x!tt.ptr<f32>>
    %57 = tt.expand_dims %23, 2 : tensor<16x16xi1> -> tensor<16x16x1xi1>
    %58 = tt.broadcast %57 : tensor<16x16x1xi1> -> tensor<16x16x2xi1>
    tt.store %56, %48 mask %58 : tensor<16x16x2xi1> : tensor<16x16x2x!tt.ptr<f32>>, tensor<16x16x2xf32>
    %59 = arith.muli %7, %c2 : index
    %60 = tt.splat %59 : index -> tensor<16x16xindex>
    %61 = arith.addi %33, %60 : tensor<16x16xindex>
    %62 = arith.addi %61, %35 : tensor<16x16xindex>
    %63 = arith.addi %62, %42 : tensor<16x16xindex>
    %64 = arith.addi %63, %45 : tensor<16x16xindex>
    %65 = tt.expand_dims %64, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %66 = tt.broadcast %65 : tensor<16x16x1xindex> -> tensor<16x16x2xindex>
    %67 = arith.addi %66, %54 : tensor<16x16x2xindex>
    %68 = tt.addptr %arg0, %67 : !tt.ptr<f32>, tensor<16x16x2xindex> -> tensor<16x16x2x!tt.ptr<f32>>
    tt.store %68, %48 mask %58 : tensor<16x16x2xi1> : tensor<16x16x2x!tt.ptr<f32>>, tensor<16x16x2xf32>
    return
  }
}
