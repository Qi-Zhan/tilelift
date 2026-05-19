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
    %26 = tt.splat %5 : index -> tensor<128xindex>
    %27 = tt.splat %1 : index -> tensor<128xindex>
    %28 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 128 + s0 - 1 >= 0)"(%7, %26, %27) : (tensor<128xindex>, tensor<128xindex>, tensor<128xindex>) -> tensor<128xi1>
    %29 = tt.splat %c0_i32 : i32 -> tensor<128xi32>
    %30 = arith.cmpi eq, %12, %29 : tensor<128xi32>
    %31 = tt.splat %c8_i32 : i32 -> tensor<128xi32>
    %32 = arith.muli %12, %31 : tensor<128xi32>
    %33 = arith.addi %20, %17 : tensor<128xindex>
    %34 = tt.addptr %arg4, %33 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %35 = tt.load %34 mask %28 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %36 = tt.addptr %arg5, %33 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %37 = tt.load %36 mask %28 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %38 = math.absf %35 : tensor<128xf32>
    %39 = tt.splat %cst_0 : f32 -> tensor<128xf32>
    %40 = arith.cmpf oeq, %38, %39 : tensor<128xf32>
    %41 = tt.splat %cst : f32 -> tensor<128xf32>
    %42 = arith.select %40, %41, %35 : tensor<128xi1>, tensor<128xf32>
    %43 = math.absf %37 : tensor<128xf32>
    %44 = arith.cmpf oeq, %43, %39 : tensor<128xf32>
    %45 = arith.select %44, %41, %37 : tensor<128xi1>, tensor<128xf32>
    %46 = arith.maximumf %42, %45 : tensor<128xf32>
    %47 = arith.subf %42, %46 : tensor<128xf32>
    %48 = arith.subf %45, %46 : tensor<128xf32>
    %49 = math.exp %47 : tensor<128xf32>
    %50 = math.exp %48 : tensor<128xf32>
    %51 = arith.addf %49, %50 : tensor<128xf32>
    %52 = arith.divf %49, %51 : tensor<128xf32>
    %53 = arith.divf %50, %51 : tensor<128xf32>
    %54 = arith.cmpi slt, %32, %21 : tensor<128xi32>
    %55 = arith.andi %28, %54 : tensor<128xi1>
    %56 = tt.splat %c8 : index -> tensor<128xindex>
    %57 = arith.muli %13, %56 : tensor<128xindex>
    %58 = tt.make_range 0 to 8 : tensor<8xindex>
    %59 = tt.expand_dims %58, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %60 = tt.broadcast %59 : tensor<1x8xindex> -> tensor<128x8xindex>
    %61 = tt.expand_dims %57, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %62 = tt.broadcast %61 : tensor<128x1xindex> -> tensor<128x8xindex>
    %63 = arith.addi %60, %62 : tensor<128x8xindex>
    %64 = tt.expand_dims %23, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %65 = tt.broadcast %64 : tensor<128x1xindex> -> tensor<128x8xindex>
    %66 = arith.addi %63, %65 : tensor<128x8xindex>
    %67 = tt.expand_dims %25, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %68 = tt.broadcast %67 : tensor<128x1xindex> -> tensor<128x8xindex>
    %69 = arith.addi %66, %68 : tensor<128x8xindex>
    %70 = tt.addptr %arg0, %69 : !tt.ptr<bf16>, tensor<128x8xindex> -> tensor<128x8x!tt.ptr<bf16>>
    %71 = tt.addptr %arg1, %69 : !tt.ptr<bf16>, tensor<128x8xindex> -> tensor<128x8x!tt.ptr<bf16>>
    %72 = tt.expand_dims %55, 1 : tensor<128xi1> -> tensor<128x1xi1>
    %73 = tt.broadcast %72 : tensor<128x1xi1> -> tensor<128x8xi1>
    %74 = tt.load %71 mask %73 : tensor<128x8xi1> : tensor<128x8x!tt.ptr<bf16>> -> tensor<128x8xbf16>
    %75 = arith.extf %74 : tensor<128x8xbf16> to tensor<128x8xf32>
    %76 = tt.expand_dims %52, 1 : tensor<128xf32> -> tensor<128x1xf32>
    %77 = tt.broadcast %76 : tensor<128x1xf32> -> tensor<128x8xf32>
    %78 = arith.mulf %75, %77 : tensor<128x8xf32>
    %79 = tt.addptr %arg2, %69 : !tt.ptr<bf16>, tensor<128x8xindex> -> tensor<128x8x!tt.ptr<bf16>>
    %80 = tt.load %79 mask %73 : tensor<128x8xi1> : tensor<128x8x!tt.ptr<bf16>> -> tensor<128x8xbf16>
    %81 = arith.extf %80 : tensor<128x8xbf16> to tensor<128x8xf32>
    %82 = tt.expand_dims %53, 1 : tensor<128xf32> -> tensor<128x1xf32>
    %83 = tt.broadcast %82 : tensor<128x1xf32> -> tensor<128x8xf32>
    %84 = arith.mulf %81, %83 : tensor<128x8xf32>
    %85 = arith.addf %78, %84 : tensor<128x8xf32>
    %86 = arith.truncf %85 : tensor<128x8xf32> to tensor<128x8xbf16>
    tt.store %70, %86 mask %73 : tensor<128x8xi1> : tensor<128x8x!tt.ptr<bf16>>, tensor<128x8xbf16>
    %87 = arith.andi %28, %30 : tensor<128xi1>
    %88 = math.log %51 : tensor<128xf32>
    %89 = arith.addf %88, %46 : tensor<128xf32>
    %90 = tt.addptr %arg3, %33 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %90, %89 mask %87 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    return
  }
}
