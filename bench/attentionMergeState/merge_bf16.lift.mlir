module {
  func.func @launch_hecbench_master_attention_merge_bf16(%arg0: memref<?xbf16>, %arg1: memref<?xbf16>, %arg2: memref<?xbf16>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c8_i32 = arith.constant 8 : i32
    %c127_i32 = arith.constant 127 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.divsi %arg8, %c8_i32 : i32
    %1 = arith.muli %arg6, %arg7 : i32
    %2 = arith.muli %1, %0 : i32
    %3 = arith.addi %2, %c127_i32 : i32
    %4 = arith.divsi %3, %c128_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    affine.parallel (%arg9) = (0) to (symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <bf16>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <bf16>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <bf16>
      %9 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %10 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      %11 = tt.make_ptr {tile.source_arg = 5 : i32} : <f32>
      func.call @launch_hecbench_master_attention_merge_bf16_block(%6, %7, %8, %9, %10, %11, %arg6, %arg7, %arg8) : (!tt.ptr<bf16>, !tt.ptr<bf16>, !tt.ptr<bf16>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_attention_merge_bf16_block(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<f32>, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 128>, tile.block_threads = 128 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_attention_merge_bf16} {
    %cst = arith.constant 0xFF800000 : f32
    %c128 = arith.constant 128 : index
    %c128_i32 = arith.constant 128 : i32
    %c8_i32 = arith.constant 8 : i32
    %c8 = arith.constant 8 : index
    %cst_0 = arith.constant 0x7F800000 : f32
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.divsi %arg8, %c8_i32 : i32
    %3 = arith.muli %arg6, %arg7 : i32
    %4 = arith.muli %3, %2 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.muli %0, %c128_i32 : i32
    %7 = tt.make_range 0 to 128 : tensor<128xindex>
    %8 = arith.index_cast %7 : tensor<128xindex> to tensor<128xi32>
    %9 = tt.splat %6 : i32 -> tensor<128xi32>
    %10 = arith.addi %9, %8 : tensor<128xi32>
    %11 = tt.splat %2 : i32 -> tensor<128xi32>
    %12 = arith.remsi %10, %11 : tensor<128xi32>
    %13 = arith.index_cast %12 : tensor<128xi32> to tensor<128xindex>
    %14 = arith.divsi %10, %11 : tensor<128xi32>
    %15 = tt.splat %arg7 : i32 -> tensor<128xi32>
    %16 = arith.remsi %14, %15 : tensor<128xi32>
    %17 = arith.index_cast %16 : tensor<128xi32> to tensor<128xindex>
    %18 = arith.divsi %14, %15 : tensor<128xi32>
    %19 = arith.muli %18, %15 : tensor<128xi32>
    %20 = arith.index_cast %19 : tensor<128xi32> to tensor<128xindex>
    %21 = tt.splat %arg8 : i32 -> tensor<128xi32>
    %22 = arith.muli %19, %21 : tensor<128xi32>
    %23 = arith.index_cast %22 : tensor<128xi32> to tensor<128xindex>
    %24 = arith.muli %16, %21 : tensor<128xi32>
    %25 = arith.index_cast %24 : tensor<128xi32> to tensor<128xindex>
    %26 = arith.muli %1, %c128 : index
    %27 = tt.splat %26 : index -> tensor<128xindex>
    %28 = arith.addi %7, %27 : tensor<128xindex>
    %29 = tt.splat %5 : index -> tensor<128xindex>
    %30 = arith.cmpi slt, %28, %29 : tensor<128xindex>
    %31 = tt.splat %c0_i32 : i32 -> tensor<128xi32>
    %32 = arith.cmpi eq, %12, %31 : tensor<128xi32>
    %33 = tt.splat %c8_i32 : i32 -> tensor<128xi32>
    %34 = arith.muli %12, %33 : tensor<128xi32>
    %35 = arith.addi %20, %17 : tensor<128xindex>
    %36 = tt.addptr %arg4, %35 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %37 = tt.load %36 mask %30 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %38 = tt.addptr %arg5, %35 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %39 = tt.load %38 mask %30 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %40 = math.absf %37 : tensor<128xf32>
    %41 = tt.splat %cst_0 : f32 -> tensor<128xf32>
    %42 = arith.cmpf oeq, %40, %41 : tensor<128xf32>
    %43 = tt.splat %cst : f32 -> tensor<128xf32>
    %44 = arith.select %42, %43, %37 : tensor<128xi1>, tensor<128xf32>
    %45 = math.absf %39 : tensor<128xf32>
    %46 = arith.cmpf oeq, %45, %41 : tensor<128xf32>
    %47 = arith.select %46, %43, %39 : tensor<128xi1>, tensor<128xf32>
    %48 = arith.maximumf %44, %47 : tensor<128xf32>
    %49 = arith.subf %44, %48 : tensor<128xf32>
    %50 = arith.subf %47, %48 : tensor<128xf32>
    %51 = math.exp %49 : tensor<128xf32>
    %52 = math.exp %50 : tensor<128xf32>
    %53 = arith.addf %51, %52 : tensor<128xf32>
    %54 = arith.divf %51, %53 : tensor<128xf32>
    %55 = arith.divf %52, %53 : tensor<128xf32>
    %56 = arith.cmpi slt, %34, %21 : tensor<128xi32>
    %57 = arith.andi %30, %56 : tensor<128xi1>
    %58 = tt.splat %c8 : index -> tensor<128xindex>
    %59 = arith.muli %13, %58 : tensor<128xindex>
    %60 = tt.make_range 0 to 8 : tensor<8xindex>
    %61 = tt.expand_dims %60, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %62 = tt.broadcast %61 : tensor<1x8xindex> -> tensor<128x8xindex>
    %63 = tt.expand_dims %59, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %64 = tt.broadcast %63 : tensor<128x1xindex> -> tensor<128x8xindex>
    %65 = arith.addi %62, %64 : tensor<128x8xindex>
    %66 = tt.expand_dims %23, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %67 = tt.broadcast %66 : tensor<128x1xindex> -> tensor<128x8xindex>
    %68 = arith.addi %65, %67 : tensor<128x8xindex>
    %69 = tt.expand_dims %25, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %70 = tt.broadcast %69 : tensor<128x1xindex> -> tensor<128x8xindex>
    %71 = arith.addi %68, %70 : tensor<128x8xindex>
    %72 = tt.addptr %arg0, %71 : !tt.ptr<bf16>, tensor<128x8xindex> -> tensor<128x8x!tt.ptr<bf16>>
    %73 = tt.addptr %arg1, %71 : !tt.ptr<bf16>, tensor<128x8xindex> -> tensor<128x8x!tt.ptr<bf16>>
    %74 = tt.expand_dims %57, 1 : tensor<128xi1> -> tensor<128x1xi1>
    %75 = tt.broadcast %74 : tensor<128x1xi1> -> tensor<128x8xi1>
    %76 = tt.load %73 mask %75 : tensor<128x8xi1> : tensor<128x8x!tt.ptr<bf16>> -> tensor<128x8xbf16>
    %77 = arith.extf %76 : tensor<128x8xbf16> to tensor<128x8xf32>
    %78 = tt.expand_dims %54, 1 : tensor<128xf32> -> tensor<128x1xf32>
    %79 = tt.broadcast %78 : tensor<128x1xf32> -> tensor<128x8xf32>
    %80 = arith.mulf %77, %79 : tensor<128x8xf32>
    %81 = tt.addptr %arg2, %71 : !tt.ptr<bf16>, tensor<128x8xindex> -> tensor<128x8x!tt.ptr<bf16>>
    %82 = tt.load %81 mask %75 : tensor<128x8xi1> : tensor<128x8x!tt.ptr<bf16>> -> tensor<128x8xbf16>
    %83 = arith.extf %82 : tensor<128x8xbf16> to tensor<128x8xf32>
    %84 = tt.expand_dims %55, 1 : tensor<128xf32> -> tensor<128x1xf32>
    %85 = tt.broadcast %84 : tensor<128x1xf32> -> tensor<128x8xf32>
    %86 = arith.mulf %83, %85 : tensor<128x8xf32>
    %87 = arith.addf %80, %86 : tensor<128x8xf32>
    %88 = arith.truncf %87 : tensor<128x8xf32> to tensor<128x8xbf16>
    tt.store %72, %88 mask %75 : tensor<128x8xi1> : tensor<128x8x!tt.ptr<bf16>>, tensor<128x8xbf16>
    %89 = arith.andi %30, %32 : tensor<128xi1>
    %90 = math.log %53 : tensor<128xf32>
    %91 = arith.addf %90, %48 : tensor<128xf32>
    %92 = tt.addptr %arg3, %35 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %92, %91 mask %89 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    return
  }
}
