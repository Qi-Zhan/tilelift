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
  func.func @launch_hecbench_master_convolution_separable_cols_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hecbench_master_convolution_separable_cols_f32} {
    %c4 = arith.constant 4 : index
    %c15 = arith.constant 15 : index
    %c7 = arith.constant 7 : index
    %c3 = arith.constant 3 : index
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
      %3 = tt.make_range 0 to 128 : tensor<128xindex>
      %4 = tt.splat %c3 : index -> tensor<128xindex>
      %5 = arith.shrui %3, %4 : tensor<128xindex>
      %6 = tt.splat %c81 : index -> tensor<128xindex>
      %7 = arith.muli %5, %6 : tensor<128xindex>
      %8 = tt.splat %c7 : index -> tensor<128xindex>
      %9 = arith.andi %3, %8 : tensor<128xindex>
      %10 = arith.muli %arg6, %c8 : index
      %11 = tt.splat %10 : index -> tensor<128xindex>
      %12 = arith.addi %9, %11 : tensor<128xindex>
      %13 = arith.addi %7, %12 : tensor<128xindex>
      %14 = tt.addptr %2, %13 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %15 = arith.index_cast %arg3 : i32 to index
      %16 = arith.muli %arg6, %15 : index
      %17 = arith.muli %16, %c8 : index
      %18 = tt.splat %17 : index -> tensor<128xindex>
      %19 = arith.addi %18, %5 : tensor<128xindex>
      %20 = arith.index_cast %0 : i32 to index
      %21 = arith.muli %20, %c16 : index
      %22 = tt.splat %21 : index -> tensor<128xindex>
      %23 = arith.addi %19, %22 : tensor<128xindex>
      %24 = arith.index_cast %1 : i32 to index
      %25 = arith.muli %24, %c64 : index
      %26 = tt.splat %25 : index -> tensor<128xindex>
      %27 = arith.addi %9, %26 : tensor<128xindex>
      %28 = tt.splat %c-8 : index -> tensor<128xindex>
      %29 = arith.addi %27, %28 : tensor<128xindex>
      %30 = tt.splat %15 : index -> tensor<128xindex>
      %31 = arith.muli %29, %30 : tensor<128xindex>
      %32 = arith.addi %23, %31 : tensor<128xindex>
      %33 = tt.addptr %arg1, %32 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %34 = tt.load %33 : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      tt.store %14, %34 : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    }
    affine.for %arg6 = 1 to 9 {
      %3 = arith.index_cast %arg3 : i32 to index
      %4 = arith.muli %arg6, %3 : index
      %5 = arith.muli %4, %c8 : index
      %6 = tt.splat %5 : index -> tensor<128xindex>
      %7 = tt.make_range 0 to 128 : tensor<128xindex>
      %8 = tt.splat %c15 : index -> tensor<128xindex>
      %9 = arith.andi %7, %8 : tensor<128xindex>
      %10 = arith.addi %6, %9 : tensor<128xindex>
      %11 = arith.index_cast %0 : i32 to index
      %12 = arith.muli %11, %c16 : index
      %13 = tt.splat %12 : index -> tensor<128xindex>
      %14 = arith.addi %10, %13 : tensor<128xindex>
      %15 = tt.splat %c4 : index -> tensor<128xindex>
      %16 = arith.shrui %7, %15 : tensor<128xindex>
      %17 = arith.index_cast %1 : i32 to index
      %18 = arith.muli %17, %c64 : index
      %19 = tt.splat %18 : index -> tensor<128xindex>
      %20 = arith.addi %16, %19 : tensor<128xindex>
      %21 = tt.splat %c-8 : index -> tensor<128xindex>
      %22 = arith.addi %20, %21 : tensor<128xindex>
      %23 = tt.splat %3 : index -> tensor<128xindex>
      %24 = arith.muli %22, %23 : tensor<128xindex>
      %25 = arith.addi %14, %24 : tensor<128xindex>
      %26 = tt.addptr %arg0, %25 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %27 = tt.splat %cst : f32 -> tensor<128xf32>
      %28 = affine.for %arg7 = -8 to 9 iter_args(%arg8 = %27) -> (tensor<128xf32>) {
        %29 = arith.subi %c8, %arg7 : index
        %30 = tt.addptr %arg2, %29 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %31 = tt.load %30 : !tt.ptr<f32> -> f32
        %32 = tt.splat %31 : f32 -> tensor<128xf32>
        %33 = tt.splat %c81 : index -> tensor<128xindex>
        %34 = arith.muli %9, %33 : tensor<128xindex>
        %35 = tt.splat %arg7 : index -> tensor<128xindex>
        %36 = arith.addi %16, %35 : tensor<128xindex>
        %37 = arith.muli %arg6, %c8 : index
        %38 = tt.splat %37 : index -> tensor<128xindex>
        %39 = arith.addi %36, %38 : tensor<128xindex>
        %40 = arith.addi %34, %39 : tensor<128xindex>
        %41 = tt.addptr %2, %40 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
        %42 = tt.load %41 : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
        %43 = arith.mulf %32, %42 : tensor<128xf32>
        %44 = arith.addf %arg8, %43 : tensor<128xf32>
        affine.yield %44 : tensor<128xf32>
      }
      tt.store %26, %28 : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    }
    return
  }
}
