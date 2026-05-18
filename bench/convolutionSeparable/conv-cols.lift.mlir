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
    %c81 = arith.constant 81 : index
    %c-8 = arith.constant -8 : index
    %c64 = arith.constant 64 : index
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    %5 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 81>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %6 = tt.make_range 0 to 16 : tensor<16xindex>
    %7 = tt.expand_dims %6, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %8 = tt.broadcast %7 : tensor<16x1xindex> -> tensor<16x8xindex>
    %9 = tt.make_range 0 to 8 : tensor<8xindex>
    %10 = tt.expand_dims %9, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %11 = tt.broadcast %10 : tensor<1x8xindex> -> tensor<16x8xindex>
    affine.for %arg6 = 1 to 9 {
      %24 = arith.muli %arg6, %4 : index
      %25 = arith.muli %24, %c8 : index
      %26 = tt.splat %25 : index -> tensor<16x8xindex>
      %27 = arith.addi %26, %8 : tensor<16x8xindex>
      %28 = arith.muli %1, %c16 : index
      %29 = tt.splat %28 : index -> tensor<16x8xindex>
      %30 = arith.addi %27, %29 : tensor<16x8xindex>
      %31 = arith.muli %3, %c64 : index
      %32 = tt.splat %31 : index -> tensor<16x8xindex>
      %33 = arith.addi %11, %32 : tensor<16x8xindex>
      %34 = tt.splat %c-8 : index -> tensor<16x8xindex>
      %35 = arith.addi %33, %34 : tensor<16x8xindex>
      %36 = tt.splat %4 : index -> tensor<16x8xindex>
      %37 = arith.muli %35, %36 : tensor<16x8xindex>
      %38 = arith.addi %30, %37 : tensor<16x8xindex>
      %39 = tt.addptr %arg1, %38 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      %40 = tt.load %39 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %41 = arith.muli %arg6, %c8 : index
      %42 = tt.splat %41 : index -> tensor<16x8xindex>
      %43 = arith.addi %11, %42 : tensor<16x8xindex>
      %44 = tt.splat %c81 : index -> tensor<16x8xindex>
      %45 = arith.muli %8, %44 : tensor<16x8xindex>
      %46 = arith.addi %45, %43 : tensor<16x8xindex>
      %47 = tt.addptr %5, %46 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      tt.store %47, %40 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
    }
    %12 = arith.muli %1, %c16 : index
    %13 = tt.splat %12 : index -> tensor<16x8xindex>
    %14 = arith.muli %3, %c64 : index
    %15 = tt.splat %14 : index -> tensor<16x8xindex>
    %16 = arith.addi %11, %15 : tensor<16x8xindex>
    %17 = tt.splat %c-8 : index -> tensor<16x8xindex>
    %18 = arith.addi %16, %17 : tensor<16x8xindex>
    %19 = tt.splat %4 : index -> tensor<16x8xindex>
    %20 = arith.muli %18, %19 : tensor<16x8xindex>
    %21 = tt.splat %cst : f32 -> tensor<16x8xf32>
    %22 = tt.splat %c81 : index -> tensor<16x8xindex>
    %23 = arith.muli %8, %22 : tensor<16x8xindex>
    affine.for %arg6 = 1 to 9 {
      %24 = affine.for %arg7 = -8 to 9 iter_args(%arg8 = %21) -> (tensor<16x8xf32>) {
        %32 = arith.subi %c8, %arg7 : index
        %33 = tt.addptr %arg2, %32 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %34 = tt.load %33 : !tt.ptr<f32> -> f32
        %35 = tt.splat %arg7 : index -> tensor<16x8xindex>
        %36 = arith.addi %11, %35 : tensor<16x8xindex>
        %37 = arith.muli %arg6, %c8 : index
        %38 = tt.splat %37 : index -> tensor<16x8xindex>
        %39 = arith.addi %36, %38 : tensor<16x8xindex>
        %40 = arith.addi %23, %39 : tensor<16x8xindex>
        %41 = tt.addptr %5, %40 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
        %42 = tt.load %41 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        %43 = tt.splat %34 : f32 -> tensor<16x8xf32>
        %44 = arith.mulf %43, %42 : tensor<16x8xf32>
        %45 = arith.addf %arg8, %44 : tensor<16x8xf32>
        affine.yield %45 : tensor<16x8xf32>
      }
      %25 = arith.muli %arg6, %4 : index
      %26 = arith.muli %25, %c8 : index
      %27 = tt.splat %26 : index -> tensor<16x8xindex>
      %28 = arith.addi %27, %8 : tensor<16x8xindex>
      %29 = arith.addi %28, %13 : tensor<16x8xindex>
      %30 = arith.addi %29, %20 : tensor<16x8xindex>
      %31 = tt.addptr %arg0, %30 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      tt.store %31, %24 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
    }
    return
  }
}
