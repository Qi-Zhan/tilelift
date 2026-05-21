module {
  func.func @launch_hecbench_master_cross_entropy_loss_bwd_f16(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: memref<?xi64>, %arg4: memref<?xf16>, %arg5: memref<?xi64>, %arg6: memref<?xf16>) attributes {llvm.linkage = #llvm.linkage<external>} {
    affine.parallel (%arg7, %arg8) = (0, 0) to (137, 128) {
      %0 = tt.make_ptr {tile.source_arg = 0 : i32} : <f16>
      %1 = tt.make_ptr {tile.source_arg = 1 : i32} : <f16>
      %2 = tt.make_ptr {tile.source_arg = 2 : i32} : <f16>
      %3 = tt.make_ptr {tile.source_arg = 3 : i32} : <i64>
      %4 = tt.make_ptr {tile.source_arg = 4 : i32} : <f16>
      %5 = tt.make_ptr {tile.source_arg = 5 : i32} : <i64>
      %6 = tt.make_ptr {tile.source_arg = 6 : i32} : <f16>
      func.call @launch_hecbench_master_cross_entropy_loss_bwd_f16_block(%0, %1, %2, %3, %4, %5, %6) : (!tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<i64>, !tt.ptr<f16>, !tt.ptr<i64>, !tt.ptr<f16>) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_cross_entropy_loss_bwd_f16_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: !tt.ptr<i64>, %arg4: !tt.ptr<f16>, %arg5: !tt.ptr<i64>, %arg6: !tt.ptr<f16>) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 64>, tile.block_threads = 64 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_cross_entropy_loss_bwd_f16} {
    %c707292 = arith.constant 707292 : index
    %true = arith.constant true
    %c8732 = arith.constant 8732 : index
    %c8731 = arith.constant 8731 : index
    %c64 = arith.constant 64 : index
    %c707292_i32 = arith.constant 707292 : i32
    %c0_i64 = arith.constant 0 : i64
    %c8732_i32 = arith.constant 8732 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %0, %c64_i32 : i32
    %5 = arith.muli %2, %c707292_i32 : i32
    %6 = tt.make_range 0 to 64 : tensor<64xindex>
    %7 = arith.index_cast %6 : tensor<64xindex> to tensor<64xi32>
    %8 = tt.splat %4 : i32 -> tensor<64xi32>
    %9 = arith.addi %8, %7 : tensor<64xi32>
    %10 = arith.muli %1, %c64 : index
    %11 = tt.splat %10 : index -> tensor<64xindex>
    %12 = arith.addi %6, %11 : tensor<64xindex>
    %13 = tt.splat %c8731 : index -> tensor<64xindex>
    %14 = arith.cmpi sle, %12, %13 : tensor<64xindex>
    %15 = arith.muli %3, %c8732 : index
    %16 = tt.splat %15 : index -> tensor<64xindex>
    %17 = arith.addi %6, %16 : tensor<64xindex>
    %18 = arith.addi %17, %11 : tensor<64xindex>
    %19 = tt.addptr %arg3, %18 : !tt.ptr<i64>, tensor<64xindex> -> tensor<64x!tt.ptr<i64>>
    %20 = tt.load %19 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<i64>> -> tensor<64xi64>
    %21 = arith.trunci %20 : tensor<64xi64> to tensor<64xi32>
    %22 = tt.splat %c8732_i32 : i32 -> tensor<64xi32>
    %23 = arith.muli %21, %22 : tensor<64xi32>
    %24 = tt.splat %5 : i32 -> tensor<64xi32>
    %25 = arith.addi %24, %23 : tensor<64xi32>
    %26 = arith.addi %25, %9 : tensor<64xi32>
    %27 = tt.addptr %arg5, %18 : !tt.ptr<i64>, tensor<64xindex> -> tensor<64x!tt.ptr<i64>>
    %28 = tt.load %27 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<i64>> -> tensor<64xi64>
    %29 = tt.splat %c0_i64 : i64 -> tensor<64xi64>
    %30 = arith.cmpi ne, %28, %29 : tensor<64xi64>
    %31 = arith.andi %14, %30 : tensor<64xi1>
    %32 = tt.addptr %arg1, %18 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
    %33 = tt.load %32 mask %31 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %34 = tt.addptr %arg2, %18 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
    %35 = tt.load %34 mask %31 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %36 = arith.addf %33, %35 : tensor<64xf16>
    %37 = arith.negf %36 : tensor<64xf16>
    %38 = tt.splat %true : i1 -> tensor<64xi1>
    %39 = arith.xori %30, %38 : tensor<64xi1>
    %40 = arith.andi %14, %39 : tensor<64xi1>
    %41 = tt.load %32 mask %40 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %42 = arith.negf %41 : tensor<64xf16>
    %43 = arith.select %30, %37, %42 : tensor<64xi1>, tensor<64xf16>
    %44 = tt.addptr %arg4, %18 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
    %45 = tt.load %44 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %46 = arith.mulf %43, %45 : tensor<64xf16>
    %47 = arith.index_cast %26 : tensor<64xi32> to tensor<64xindex>
    %48 = tt.addptr %arg0, %47 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
    %49 = tt.load %48 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %50 = arith.mulf %46, %49 : tensor<64xf16>
    %51 = arith.extf %50 : tensor<64xf16> to tensor<64xf32>
    %52 = arith.extf %46 : tensor<64xf16> to tensor<64xf32>
    affine.for %arg7 = 0 to 81 {
      %53 = arith.index_cast %arg7 : index to i32
      %54 = arith.muli %3, %c707292 : index
      %55 = tt.splat %54 : index -> tensor<64xindex>
      %56 = arith.addi %6, %55 : tensor<64xindex>
      %57 = arith.addi %56, %11 : tensor<64xindex>
      %58 = arith.muli %arg7, %c8732 : index
      %59 = tt.splat %58 : index -> tensor<64xindex>
      %60 = arith.addi %57, %59 : tensor<64xindex>
      %61 = tt.addptr %arg0, %60 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
      %62 = tt.load %61 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
      %63 = arith.extf %62 : tensor<64xf16> to tensor<64xf32>
      %64 = math.exp %63 {tilelift.fast_math} : tensor<64xf32>
      %65 = arith.truncf %64 : tensor<64xf32> to tensor<64xf16>
      %66 = arith.extf %65 : tensor<64xf16> to tensor<64xf32>
      %67 = arith.mulf %66, %51 : tensor<64xf32>
      %68 = tt.splat %53 : i32 -> tensor<64xi32>
      %69 = arith.cmpi eq, %68, %21 : tensor<64xi32>
      %70 = arith.subf %52, %67 : tensor<64xf32>
      %71 = arith.negf %67 : tensor<64xf32>
      %72 = arith.select %69, %70, %71 : tensor<64xi1>, tensor<64xf32>
      %73 = arith.truncf %72 : tensor<64xf32> to tensor<64xf16>
      %74 = tt.addptr %arg6, %60 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
      tt.store %74, %73 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f16>>, tensor<64xf16>
    }
    return
  }
}
