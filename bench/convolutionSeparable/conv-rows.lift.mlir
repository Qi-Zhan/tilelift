module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution_separable_rows_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c16_i32 = arith.constant 16 : i32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = arith.divsi %arg3, %c8_i32 : i32
    %1 = arith.divsi %0, %c16_i32 : i32
    %2 = arith.divsi %arg4, %c4_i32 : i32
    %3 = arith.index_cast %1 : i32 to index
    %4 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%3), symbol(%4)) {
      %5 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_convolution_separable_rows_f32_block(%5, %6, %7, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_convolution_separable_rows_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 16, 4>, tile.block_threads = 64 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_convolution_separable_rows_f32} {
    %c15 = arith.constant 15 : index
    %c8 = arith.constant 8 : index
    %c144 = arith.constant 144 : index
    %c-129 = arith.constant -129 : index
    %c0 = arith.constant 0 : index
    %c160 = arith.constant 160 : index
    %c-16 = arith.constant -16 : index
    %c4 = arith.constant 4 : index
    %c128 = arith.constant 128 : index
    %c16 = arith.constant 16 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = tt.make_ptr {tile.alloc_shape = array<i64: 4, 160>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    affine.for %arg6 = 1 to 9 {
      %44 = tt.make_range 0 to 64 : tensor<64xindex>
      %45 = tt.splat %c4 : index -> tensor<64xindex>
      %46 = arith.shrui %44, %45 : tensor<64xindex>
      %47 = tt.splat %c160 : index -> tensor<64xindex>
      %48 = arith.muli %46, %47 : tensor<64xindex>
      %49 = tt.splat %c15 : index -> tensor<64xindex>
      %50 = arith.andi %44, %49 : tensor<64xindex>
      %51 = arith.addi %48, %50 : tensor<64xindex>
      %52 = arith.muli %arg6, %c16 : index
      %53 = tt.splat %52 : index -> tensor<64xindex>
      %54 = arith.addi %51, %53 : tensor<64xindex>
      %55 = tt.addptr %2, %54 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %56 = arith.addi %53, %50 : tensor<64xindex>
      %57 = arith.index_cast %0 : i32 to index
      %58 = arith.muli %57, %c128 : index
      %59 = tt.splat %58 : index -> tensor<64xindex>
      %60 = arith.addi %56, %59 : tensor<64xindex>
      %61 = arith.index_cast %1 : i32 to index
      %62 = arith.muli %61, %c4 : index
      %63 = tt.splat %62 : index -> tensor<64xindex>
      %64 = arith.addi %46, %63 : tensor<64xindex>
      %65 = arith.index_cast %arg3 : i32 to index
      %66 = tt.splat %65 : index -> tensor<64xindex>
      %67 = arith.muli %64, %66 : tensor<64xindex>
      %68 = arith.addi %60, %67 : tensor<64xindex>
      %69 = tt.splat %c-16 : index -> tensor<64xindex>
      %70 = arith.addi %68, %69 : tensor<64xindex>
      %71 = tt.addptr %arg1, %70 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %72 = tt.load %71 : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
      tt.store %55, %72 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    }
    %3 = tt.make_range 0 to 64 : tensor<64xindex>
    %4 = tt.splat %c4 : index -> tensor<64xindex>
    %5 = arith.shrui %3, %4 : tensor<64xindex>
    %6 = tt.splat %c160 : index -> tensor<64xindex>
    %7 = arith.muli %5, %6 : tensor<64xindex>
    %8 = tt.splat %c15 : index -> tensor<64xindex>
    %9 = arith.andi %3, %8 : tensor<64xindex>
    %10 = arith.addi %7, %9 : tensor<64xindex>
    %11 = tt.addptr %2, %10 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %12 = tt.splat %c0 : index -> tensor<64xindex>
    %13 = arith.index_cast %0 : i32 to index
    %14 = arith.muli %13, %c128 : index
    %15 = tt.splat %14 : index -> tensor<64xindex>
    %16 = arith.addi %9, %15 : tensor<64xindex>
    %17 = tt.splat %c-16 : index -> tensor<64xindex>
    %18 = arith.addi %16, %17 : tensor<64xindex>
    %19 = arith.cmpi sle, %12, %18 : tensor<64xindex>
    %20 = arith.index_cast %1 : i32 to index
    %21 = arith.muli %20, %c4 : index
    %22 = tt.splat %21 : index -> tensor<64xindex>
    %23 = arith.addi %5, %22 : tensor<64xindex>
    %24 = arith.index_cast %arg3 : i32 to index
    %25 = tt.splat %24 : index -> tensor<64xindex>
    %26 = arith.muli %23, %25 : tensor<64xindex>
    %27 = arith.addi %16, %26 : tensor<64xindex>
    %28 = arith.addi %27, %17 : tensor<64xindex>
    %29 = tt.addptr %arg1, %28 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %30 = tt.load %29 mask %19 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %31 = tt.splat %cst : f32 -> tensor<64xf32>
    %32 = arith.select %19, %30, %31 : tensor<64xi1>, tensor<64xf32>
    tt.store %11, %32 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    %33 = tt.splat %c144 : index -> tensor<64xindex>
    %34 = arith.addi %10, %33 : tensor<64xindex>
    %35 = tt.addptr %2, %34 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %36 = arith.addi %24, %c-129 : index
    %37 = tt.splat %36 : index -> tensor<64xindex>
    %38 = arith.cmpi sle, %16, %37 : tensor<64xindex>
    %39 = tt.splat %c128 : index -> tensor<64xindex>
    %40 = arith.addi %27, %39 : tensor<64xindex>
    %41 = tt.addptr %arg1, %40 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %42 = tt.load %41 mask %38 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %43 = arith.select %38, %42, %31 : tensor<64xi1>, tensor<64xf32>
    tt.store %35, %43 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    affine.for %arg6 = 1 to 9 {
      %44 = arith.muli %arg6, %c16 : index
      %45 = tt.splat %44 : index -> tensor<64xindex>
      %46 = arith.addi %45, %9 : tensor<64xindex>
      %47 = arith.addi %46, %15 : tensor<64xindex>
      %48 = arith.addi %47, %26 : tensor<64xindex>
      %49 = arith.addi %48, %17 : tensor<64xindex>
      %50 = tt.addptr %arg0, %49 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %51 = affine.for %arg7 = -8 to 9 iter_args(%arg8 = %31) -> (tensor<64xf32>) {
        %52 = arith.subi %c8, %arg7 : index
        %53 = tt.addptr %arg2, %52 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %54 = tt.load %53 : !tt.ptr<f32> -> f32
        %55 = tt.splat %54 : f32 -> tensor<64xf32>
        %56 = arith.addi %9, %7 : tensor<64xindex>
        %57 = arith.addi %56, %45 : tensor<64xindex>
        %58 = tt.splat %arg7 : index -> tensor<64xindex>
        %59 = arith.addi %57, %58 : tensor<64xindex>
        %60 = tt.addptr %2, %59 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
        %61 = tt.load %60 : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
        %62 = arith.mulf %55, %61 : tensor<64xf32>
        %63 = arith.addf %arg8, %62 : tensor<64xf32>
        affine.yield %63 : tensor<64xf32>
      }
      tt.store %50, %51 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    }
    return
  }
}
