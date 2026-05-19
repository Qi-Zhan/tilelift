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
    %c64 = arith.constant 64 : index
    %c8732 = arith.constant 8732 : index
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
    %10 = tt.splat %1 : index -> tensor<64xindex>
    %11 = tt.mask "(d0)[s0] : (-d0 - s0 * 64 + 8731 >= 0)"(%6, %10) : (tensor<64xindex>, tensor<64xindex>) -> tensor<64xi1>
    %12 = arith.muli %3, %c8732 : index
    %13 = tt.splat %12 : index -> tensor<64xindex>
    %14 = arith.addi %6, %13 : tensor<64xindex>
    %15 = arith.muli %1, %c64 : index
    %16 = tt.splat %15 : index -> tensor<64xindex>
    %17 = arith.addi %14, %16 : tensor<64xindex>
    %18 = tt.addptr %arg3, %17 : !tt.ptr<i64>, tensor<64xindex> -> tensor<64x!tt.ptr<i64>>
    %19 = tt.load %18 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<i64>> -> tensor<64xi64>
    %20 = arith.trunci %19 : tensor<64xi64> to tensor<64xi32>
    %21 = tt.splat %c8732_i32 : i32 -> tensor<64xi32>
    %22 = arith.muli %20, %21 : tensor<64xi32>
    %23 = tt.splat %5 : i32 -> tensor<64xi32>
    %24 = arith.addi %23, %22 : tensor<64xi32>
    %25 = arith.addi %24, %9 : tensor<64xi32>
    %26 = tt.addptr %arg5, %17 : !tt.ptr<i64>, tensor<64xindex> -> tensor<64x!tt.ptr<i64>>
    %27 = tt.load %26 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<i64>> -> tensor<64xi64>
    %28 = tt.splat %c0_i64 : i64 -> tensor<64xi64>
    %29 = arith.cmpi ne, %27, %28 : tensor<64xi64>
    %30 = arith.andi %11, %29 : tensor<64xi1>
    %31 = tt.addptr %arg1, %17 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
    %32 = tt.load %31 mask %30 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %33 = tt.addptr %arg2, %17 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
    %34 = tt.load %33 mask %30 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %35 = arith.addf %32, %34 : tensor<64xf16>
    %36 = arith.negf %35 : tensor<64xf16>
    %37 = tt.splat %true : i1 -> tensor<64xi1>
    %38 = arith.xori %29, %37 : tensor<64xi1>
    %39 = arith.andi %11, %38 : tensor<64xi1>
    %40 = tt.load %31 mask %39 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %41 = arith.negf %40 : tensor<64xf16>
    %42 = arith.select %29, %36, %41 : tensor<64xi1>, tensor<64xf16>
    %43 = tt.addptr %arg4, %17 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
    %44 = tt.load %43 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %45 = arith.mulf %42, %44 : tensor<64xf16>
    %46 = arith.index_cast %25 : tensor<64xi32> to tensor<64xindex>
    %47 = tt.addptr %arg0, %46 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
    %48 = tt.load %47 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
    %49 = arith.mulf %45, %48 : tensor<64xf16>
    %50 = arith.extf %49 : tensor<64xf16> to tensor<64xf32>
    %51 = arith.extf %45 : tensor<64xf16> to tensor<64xf32>
    affine.for %arg7 = 0 to 81 {
      %52 = arith.index_cast %arg7 : index to i32
      %53 = arith.muli %arg7, %c8732 : index
      %54 = tt.splat %53 : index -> tensor<64xindex>
      %55 = arith.addi %6, %54 : tensor<64xindex>
      %56 = arith.muli %3, %c707292 : index
      %57 = tt.splat %56 : index -> tensor<64xindex>
      %58 = arith.addi %55, %57 : tensor<64xindex>
      %59 = arith.addi %58, %16 : tensor<64xindex>
      %60 = tt.addptr %arg0, %59 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
      %61 = tt.load %60 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<f16>> -> tensor<64xf16>
      %62 = arith.extf %61 : tensor<64xf16> to tensor<64xf32>
      %63 = math.exp %62 {tilelift.fast_math} : tensor<64xf32>
      %64 = arith.truncf %63 : tensor<64xf32> to tensor<64xf16>
      %65 = arith.extf %64 : tensor<64xf16> to tensor<64xf32>
      %66 = arith.mulf %65, %50 : tensor<64xf32>
      %67 = tt.splat %52 : i32 -> tensor<64xi32>
      %68 = arith.cmpi eq, %67, %20 : tensor<64xi32>
      %69 = arith.subf %51, %66 : tensor<64xf32>
      %70 = arith.negf %66 : tensor<64xf32>
      %71 = arith.select %68, %69, %70 : tensor<64xi1>, tensor<64xf32>
      %72 = arith.truncf %71 : tensor<64xf32> to tensor<64xf16>
      %73 = tt.addptr %arg6, %59 : !tt.ptr<f16>, tensor<64xindex> -> tensor<64x!tt.ptr<f16>>
      tt.store %73, %72 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<f16>>, tensor<64xf16>
    }
    return
  }
}
