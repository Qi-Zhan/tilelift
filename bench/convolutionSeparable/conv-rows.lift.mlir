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
      %42 = tt.make_range 0 to 64 : tensor<64xindex>
      %43 = tt.splat %c4 : index -> tensor<64xindex>
      %44 = arith.shrui %42, %43 : tensor<64xindex>
      %45 = tt.splat %c160 : index -> tensor<64xindex>
      %46 = arith.muli %44, %45 : tensor<64xindex>
      %47 = tt.splat %c15 : index -> tensor<64xindex>
      %48 = arith.andi %42, %47 : tensor<64xindex>
      %49 = arith.muli %arg6, %c16 : index
      %50 = tt.splat %49 : index -> tensor<64xindex>
      %51 = arith.addi %48, %50 : tensor<64xindex>
      %52 = arith.addi %46, %51 : tensor<64xindex>
      %53 = tt.addptr %2, %52 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %54 = arith.addi %50, %48 : tensor<64xindex>
      %55 = arith.index_cast %0 : i32 to index
      %56 = arith.muli %55, %c128 : index
      %57 = tt.splat %56 : index -> tensor<64xindex>
      %58 = arith.addi %54, %57 : tensor<64xindex>
      %59 = arith.index_cast %1 : i32 to index
      %60 = arith.muli %59, %c4 : index
      %61 = tt.splat %60 : index -> tensor<64xindex>
      %62 = arith.addi %44, %61 : tensor<64xindex>
      %63 = arith.index_cast %arg3 : i32 to index
      %64 = tt.splat %63 : index -> tensor<64xindex>
      %65 = arith.muli %62, %64 : tensor<64xindex>
      %66 = arith.addi %58, %65 : tensor<64xindex>
      %67 = tt.splat %c-16 : index -> tensor<64xindex>
      %68 = arith.addi %66, %67 : tensor<64xindex>
      %69 = tt.addptr %arg1, %68 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %70 = tt.load %69 : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
      tt.store %53, %70 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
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
    %12 = arith.index_cast %0 : i32 to index
    %13 = tt.splat %12 : index -> tensor<64xindex>
    %14 = tt.mask "(d0)[s0] : (d0 + s0 * 128 - 16 >= 0)"(%9, %13) : (tensor<64xindex>, tensor<64xindex>) -> tensor<64xi1>
    %15 = arith.muli %12, %c128 : index
    %16 = tt.splat %15 : index -> tensor<64xindex>
    %17 = arith.addi %9, %16 : tensor<64xindex>
    %18 = arith.index_cast %1 : i32 to index
    %19 = arith.muli %18, %c4 : index
    %20 = tt.splat %19 : index -> tensor<64xindex>
    %21 = arith.addi %5, %20 : tensor<64xindex>
    %22 = arith.index_cast %arg3 : i32 to index
    %23 = tt.splat %22 : index -> tensor<64xindex>
    %24 = arith.muli %21, %23 : tensor<64xindex>
    %25 = arith.addi %17, %24 : tensor<64xindex>
    %26 = tt.splat %c-16 : index -> tensor<64xindex>
    %27 = arith.addi %25, %26 : tensor<64xindex>
    %28 = tt.addptr %arg1, %27 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %29 = tt.load %28 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %30 = tt.splat %cst : f32 -> tensor<64xf32>
    %31 = arith.select %14, %29, %30 : tensor<64xi1>, tensor<64xf32>
    tt.store %11, %31 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    %32 = tt.splat %c144 : index -> tensor<64xindex>
    %33 = arith.addi %9, %32 : tensor<64xindex>
    %34 = arith.addi %7, %33 : tensor<64xindex>
    %35 = tt.addptr %2, %34 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %36 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 128 + s0 - 129 >= 0)"(%9, %23, %13) : (tensor<64xindex>, tensor<64xindex>, tensor<64xindex>) -> tensor<64xi1>
    %37 = tt.splat %c128 : index -> tensor<64xindex>
    %38 = arith.addi %25, %37 : tensor<64xindex>
    %39 = tt.addptr %arg1, %38 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %40 = tt.load %39 mask %36 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %41 = arith.select %36, %40, %30 : tensor<64xi1>, tensor<64xf32>
    tt.store %35, %41 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    affine.for %arg6 = 1 to 9 {
      %42 = arith.muli %arg6, %c16 : index
      %43 = tt.splat %42 : index -> tensor<64xindex>
      %44 = arith.addi %43, %9 : tensor<64xindex>
      %45 = arith.addi %44, %16 : tensor<64xindex>
      %46 = arith.addi %45, %24 : tensor<64xindex>
      %47 = arith.addi %46, %26 : tensor<64xindex>
      %48 = tt.addptr %arg0, %47 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %49 = affine.for %arg7 = -8 to 9 iter_args(%arg8 = %30) -> (tensor<64xf32>) {
        %50 = arith.subi %c8, %arg7 : index
        %51 = tt.addptr %arg2, %50 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %52 = tt.load %51 : !tt.ptr<f32> -> f32
        %53 = tt.splat %52 : f32 -> tensor<64xf32>
        %54 = tt.splat %arg7 : index -> tensor<64xindex>
        %55 = arith.addi %9, %54 : tensor<64xindex>
        %56 = arith.addi %55, %43 : tensor<64xindex>
        %57 = arith.addi %7, %56 : tensor<64xindex>
        %58 = tt.addptr %2, %57 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
        %59 = tt.load %58 : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
        %60 = arith.mulf %53, %59 : tensor<64xf32>
        %61 = arith.addf %arg8, %60 : tensor<64xf32>
        affine.yield %61 : tensor<64xf32>
      }
      tt.store %48, %49 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    }
    return
  }
}
