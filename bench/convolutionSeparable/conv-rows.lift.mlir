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
  func.func @launch_hecbench_master_convolution_separable_rows_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hecbench_master_convolution_separable_rows_f32} {
    %c8 = arith.constant 8 : index
    %c160 = arith.constant 160 : index
    %c-16 = arith.constant -16 : index
    %c4 = arith.constant 4 : index
    %c128 = arith.constant 128 : index
    %c16 = arith.constant 16 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    %5 = tt.make_ptr {tile.alloc_shape = array<i64: 4, 160>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %6 = tt.make_range 0 to 16 : tensor<16xindex>
    %7 = tt.expand_dims %6, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %8 = tt.broadcast %7 : tensor<16x1xindex> -> tensor<16x4xindex>
    %9 = tt.make_range 0 to 4 : tensor<4xindex>
    %10 = tt.expand_dims %9, 0 : tensor<4xindex> -> tensor<1x4xindex>
    %11 = tt.broadcast %10 : tensor<1x4xindex> -> tensor<16x4xindex>
    affine.for %arg6 = 1 to 9 {
      %23 = arith.muli %arg6, %c16 : index
      %24 = tt.splat %23 : index -> tensor<16x4xindex>
      %25 = arith.addi %24, %8 : tensor<16x4xindex>
      %26 = arith.muli %1, %c128 : index
      %27 = tt.splat %26 : index -> tensor<16x4xindex>
      %28 = arith.addi %25, %27 : tensor<16x4xindex>
      %29 = arith.muli %3, %c4 : index
      %30 = tt.splat %29 : index -> tensor<16x4xindex>
      %31 = arith.addi %11, %30 : tensor<16x4xindex>
      %32 = tt.splat %4 : index -> tensor<16x4xindex>
      %33 = arith.muli %31, %32 : tensor<16x4xindex>
      %34 = arith.addi %28, %33 : tensor<16x4xindex>
      %35 = tt.splat %c-16 : index -> tensor<16x4xindex>
      %36 = arith.addi %34, %35 : tensor<16x4xindex>
      %37 = tt.addptr %arg1, %36 : !tt.ptr<f32>, tensor<16x4xindex> -> tensor<16x4x!tt.ptr<f32>>
      %38 = tt.load %37 : tensor<16x4x!tt.ptr<f32>> -> tensor<16x4xf32>
      %39 = arith.addi %8, %24 : tensor<16x4xindex>
      %40 = tt.splat %c160 : index -> tensor<16x4xindex>
      %41 = arith.muli %11, %40 : tensor<16x4xindex>
      %42 = arith.addi %41, %39 : tensor<16x4xindex>
      %43 = tt.addptr %5, %42 : !tt.ptr<f32>, tensor<16x4xindex> -> tensor<16x4x!tt.ptr<f32>>
      tt.store %43, %38 : tensor<16x4x!tt.ptr<f32>>, tensor<16x4xf32>
    }
    %12 = arith.muli %1, %c128 : index
    %13 = tt.splat %12 : index -> tensor<16x4xindex>
    %14 = arith.muli %3, %c4 : index
    %15 = tt.splat %14 : index -> tensor<16x4xindex>
    %16 = arith.addi %11, %15 : tensor<16x4xindex>
    %17 = tt.splat %4 : index -> tensor<16x4xindex>
    %18 = arith.muli %16, %17 : tensor<16x4xindex>
    %19 = tt.splat %c-16 : index -> tensor<16x4xindex>
    %20 = tt.splat %cst : f32 -> tensor<16x4xf32>
    %21 = tt.splat %c160 : index -> tensor<16x4xindex>
    %22 = arith.muli %11, %21 : tensor<16x4xindex>
    affine.for %arg6 = 1 to 9 {
      %23 = affine.for %arg7 = -8 to 9 iter_args(%arg8 = %20) -> (tensor<16x4xf32>) {
        %31 = arith.subi %c8, %arg7 : index
        %32 = tt.addptr %arg2, %31 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %33 = tt.load %32 : !tt.ptr<f32> -> f32
        %34 = tt.splat %arg7 : index -> tensor<16x4xindex>
        %35 = arith.addi %8, %34 : tensor<16x4xindex>
        %36 = arith.muli %arg6, %c16 : index
        %37 = tt.splat %36 : index -> tensor<16x4xindex>
        %38 = arith.addi %35, %37 : tensor<16x4xindex>
        %39 = arith.addi %22, %38 : tensor<16x4xindex>
        %40 = tt.addptr %5, %39 : !tt.ptr<f32>, tensor<16x4xindex> -> tensor<16x4x!tt.ptr<f32>>
        %41 = tt.load %40 : tensor<16x4x!tt.ptr<f32>> -> tensor<16x4xf32>
        %42 = tt.splat %33 : f32 -> tensor<16x4xf32>
        %43 = arith.mulf %42, %41 : tensor<16x4xf32>
        %44 = arith.addf %arg8, %43 : tensor<16x4xf32>
        affine.yield %44 : tensor<16x4xf32>
      }
      %24 = arith.muli %arg6, %c16 : index
      %25 = tt.splat %24 : index -> tensor<16x4xindex>
      %26 = arith.addi %25, %8 : tensor<16x4xindex>
      %27 = arith.addi %26, %13 : tensor<16x4xindex>
      %28 = arith.addi %27, %18 : tensor<16x4xindex>
      %29 = arith.addi %28, %19 : tensor<16x4xindex>
      %30 = tt.addptr %arg0, %29 : !tt.ptr<f32>, tensor<16x4xindex> -> tensor<16x4x!tt.ptr<f32>>
      tt.store %30, %23 : tensor<16x4x!tt.ptr<f32>>, tensor<16x4xf32>
    }
    return
  }
}
