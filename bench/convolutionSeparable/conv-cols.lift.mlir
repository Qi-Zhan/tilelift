module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution_separable_cols_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c16_i32 = arith.constant 16 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = arith.divsi %arg3, %c16_i32 : i32
    %1 = arith.divsi %arg4, %c8_i32 : i32
    %2 = arith.divsi %1, %c8_i32 : i32
    %3 = arith.index_cast %0 : i32 to index
    %4 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%3), symbol(%4)) {
      %5 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_convolution_separable_cols_f32_block(%5, %6, %7, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_convolution_separable_cols_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 16, 8>, tile.block_threads = 128 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_convolution_separable_cols_f32} {
    %c4 = arith.constant 4 : index
    %c15 = arith.constant 15 : index
    %c7 = arith.constant 7 : index
    %c3 = arith.constant 3 : index
    %c72 = arith.constant 72 : index
    %c81 = arith.constant 81 : index
    %c-8 = arith.constant -8 : index
    %c64 = arith.constant 64 : index
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 81>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    affine.for %arg6 = 1 to 9 {
      %47 = tt.make_range 0 to 128 : tensor<128xindex>
      %48 = tt.splat %c3 : index -> tensor<128xindex>
      %49 = arith.shrui %47, %48 : tensor<128xindex>
      %50 = tt.splat %c81 : index -> tensor<128xindex>
      %51 = arith.muli %49, %50 : tensor<128xindex>
      %52 = tt.splat %c7 : index -> tensor<128xindex>
      %53 = arith.andi %47, %52 : tensor<128xindex>
      %54 = arith.muli %arg6, %c8 : index
      %55 = tt.splat %54 : index -> tensor<128xindex>
      %56 = arith.addi %53, %55 : tensor<128xindex>
      %57 = arith.addi %51, %56 : tensor<128xindex>
      %58 = tt.addptr %2, %57 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %59 = arith.index_cast %arg3 : i32 to index
      %60 = arith.muli %arg6, %59 : index
      %61 = arith.muli %60, %c8 : index
      %62 = tt.splat %61 : index -> tensor<128xindex>
      %63 = arith.addi %62, %49 : tensor<128xindex>
      %64 = arith.index_cast %0 : i32 to index
      %65 = arith.muli %64, %c16 : index
      %66 = tt.splat %65 : index -> tensor<128xindex>
      %67 = arith.addi %63, %66 : tensor<128xindex>
      %68 = arith.index_cast %1 : i32 to index
      %69 = arith.muli %68, %c64 : index
      %70 = tt.splat %69 : index -> tensor<128xindex>
      %71 = arith.addi %53, %70 : tensor<128xindex>
      %72 = tt.splat %c-8 : index -> tensor<128xindex>
      %73 = arith.addi %71, %72 : tensor<128xindex>
      %74 = tt.splat %59 : index -> tensor<128xindex>
      %75 = arith.muli %73, %74 : tensor<128xindex>
      %76 = arith.addi %67, %75 : tensor<128xindex>
      %77 = tt.addptr %arg1, %76 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %78 = tt.load %77 : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      tt.store %58, %78 : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    }
    %3 = tt.make_range 0 to 128 : tensor<128xindex>
    %4 = tt.splat %c3 : index -> tensor<128xindex>
    %5 = arith.shrui %3, %4 : tensor<128xindex>
    %6 = tt.splat %c81 : index -> tensor<128xindex>
    %7 = arith.muli %5, %6 : tensor<128xindex>
    %8 = tt.splat %c7 : index -> tensor<128xindex>
    %9 = arith.andi %3, %8 : tensor<128xindex>
    %10 = arith.addi %7, %9 : tensor<128xindex>
    %11 = tt.addptr %2, %10 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %12 = arith.index_cast %1 : i32 to index
    %13 = tt.splat %12 : index -> tensor<128xindex>
    %14 = tt.mask "(d0)[s0] : (d0 + s0 * 64 - 8 >= 0)"(%9, %13) : (tensor<128xindex>, tensor<128xindex>) -> tensor<128xi1>
    %15 = arith.index_cast %0 : i32 to index
    %16 = arith.muli %15, %c16 : index
    %17 = tt.splat %16 : index -> tensor<128xindex>
    %18 = arith.addi %5, %17 : tensor<128xindex>
    %19 = arith.muli %12, %c64 : index
    %20 = tt.splat %19 : index -> tensor<128xindex>
    %21 = arith.addi %9, %20 : tensor<128xindex>
    %22 = tt.splat %c-8 : index -> tensor<128xindex>
    %23 = arith.addi %21, %22 : tensor<128xindex>
    %24 = arith.index_cast %arg3 : i32 to index
    %25 = tt.splat %24 : index -> tensor<128xindex>
    %26 = arith.muli %23, %25 : tensor<128xindex>
    %27 = arith.addi %18, %26 : tensor<128xindex>
    %28 = tt.addptr %arg1, %27 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %29 = tt.load %28 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %30 = tt.splat %cst : f32 -> tensor<128xf32>
    %31 = arith.select %14, %29, %30 : tensor<128xi1>, tensor<128xf32>
    tt.store %11, %31 : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %32 = tt.splat %c72 : index -> tensor<128xindex>
    %33 = arith.addi %9, %32 : tensor<128xindex>
    %34 = arith.addi %7, %33 : tensor<128xindex>
    %35 = tt.addptr %2, %34 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %36 = arith.index_cast %arg4 : i32 to index
    %37 = tt.splat %36 : index -> tensor<128xindex>
    %38 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 64 + s0 - 65 >= 0)"(%9, %37, %13) : (tensor<128xindex>, tensor<128xindex>, tensor<128xindex>) -> tensor<128xi1>
    %39 = arith.muli %24, %c72 : index
    %40 = tt.splat %39 : index -> tensor<128xindex>
    %41 = arith.addi %5, %40 : tensor<128xindex>
    %42 = arith.addi %41, %17 : tensor<128xindex>
    %43 = arith.addi %42, %26 : tensor<128xindex>
    %44 = tt.addptr %arg1, %43 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %45 = tt.load %44 mask %38 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %46 = arith.select %38, %45, %30 : tensor<128xi1>, tensor<128xf32>
    tt.store %35, %46 : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    affine.for %arg6 = 1 to 9 {
      %47 = arith.muli %arg6, %24 : index
      %48 = arith.muli %47, %c8 : index
      %49 = tt.splat %48 : index -> tensor<128xindex>
      %50 = tt.splat %c15 : index -> tensor<128xindex>
      %51 = arith.andi %3, %50 : tensor<128xindex>
      %52 = arith.addi %49, %51 : tensor<128xindex>
      %53 = arith.addi %52, %17 : tensor<128xindex>
      %54 = tt.splat %c4 : index -> tensor<128xindex>
      %55 = arith.shrui %3, %54 : tensor<128xindex>
      %56 = arith.addi %55, %20 : tensor<128xindex>
      %57 = arith.addi %56, %22 : tensor<128xindex>
      %58 = arith.muli %57, %25 : tensor<128xindex>
      %59 = arith.addi %53, %58 : tensor<128xindex>
      %60 = tt.addptr %arg0, %59 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %61 = affine.for %arg7 = -8 to 9 iter_args(%arg8 = %30) -> (tensor<128xf32>) {
        %62 = arith.subi %c8, %arg7 : index
        %63 = tt.addptr %arg2, %62 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %64 = tt.load %63 : !tt.ptr<f32> -> f32
        %65 = tt.splat %64 : f32 -> tensor<128xf32>
        %66 = arith.muli %51, %6 : tensor<128xindex>
        %67 = tt.splat %arg7 : index -> tensor<128xindex>
        %68 = arith.addi %55, %67 : tensor<128xindex>
        %69 = arith.muli %arg6, %c8 : index
        %70 = tt.splat %69 : index -> tensor<128xindex>
        %71 = arith.addi %68, %70 : tensor<128xindex>
        %72 = arith.addi %66, %71 : tensor<128xindex>
        %73 = tt.addptr %2, %72 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
        %74 = tt.load %73 : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
        %75 = arith.mulf %65, %74 : tensor<128xf32>
        %76 = arith.addf %arg8, %75 : tensor<128xf32>
        affine.yield %76 : tensor<128xf32>
      }
      tt.store %60, %61 : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    }
    return
  }
}
