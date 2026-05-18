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
    %c15 = arith.constant 15 : index
    %c8 = arith.constant 8 : index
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
      %3 = tt.make_range 0 to 64 : tensor<64xindex>
      %4 = tt.splat %c4 : index -> tensor<64xindex>
      %5 = arith.shrui %3, %4 : tensor<64xindex>
      %6 = tt.splat %c160 : index -> tensor<64xindex>
      %7 = arith.muli %5, %6 : tensor<64xindex>
      %8 = tt.splat %c15 : index -> tensor<64xindex>
      %9 = arith.andi %3, %8 : tensor<64xindex>
      %10 = arith.muli %arg6, %c16 : index
      %11 = tt.splat %10 : index -> tensor<64xindex>
      %12 = arith.addi %9, %11 : tensor<64xindex>
      %13 = arith.addi %7, %12 : tensor<64xindex>
      %14 = tt.addptr %2, %13 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %15 = arith.addi %11, %9 : tensor<64xindex>
      %16 = arith.index_cast %0 : i32 to index
      %17 = arith.muli %16, %c128 : index
      %18 = tt.splat %17 : index -> tensor<64xindex>
      %19 = arith.addi %15, %18 : tensor<64xindex>
      %20 = arith.index_cast %1 : i32 to index
      %21 = arith.muli %20, %c4 : index
      %22 = tt.splat %21 : index -> tensor<64xindex>
      %23 = arith.addi %5, %22 : tensor<64xindex>
      %24 = arith.index_cast %arg3 : i32 to index
      %25 = tt.splat %24 : index -> tensor<64xindex>
      %26 = arith.muli %23, %25 : tensor<64xindex>
      %27 = arith.addi %19, %26 : tensor<64xindex>
      %28 = tt.splat %c-16 : index -> tensor<64xindex>
      %29 = arith.addi %27, %28 : tensor<64xindex>
      %30 = tt.addptr %arg1, %29 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %31 = tt.load %30 : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
      tt.store %14, %31 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    }
    affine.for %arg6 = 1 to 9 {
      %3 = arith.muli %arg6, %c16 : index
      %4 = tt.splat %3 : index -> tensor<64xindex>
      %5 = tt.make_range 0 to 64 : tensor<64xindex>
      %6 = tt.splat %c15 : index -> tensor<64xindex>
      %7 = arith.andi %5, %6 : tensor<64xindex>
      %8 = arith.addi %4, %7 : tensor<64xindex>
      %9 = arith.index_cast %0 : i32 to index
      %10 = arith.muli %9, %c128 : index
      %11 = tt.splat %10 : index -> tensor<64xindex>
      %12 = arith.addi %8, %11 : tensor<64xindex>
      %13 = tt.splat %c4 : index -> tensor<64xindex>
      %14 = arith.shrui %5, %13 : tensor<64xindex>
      %15 = arith.index_cast %1 : i32 to index
      %16 = arith.muli %15, %c4 : index
      %17 = tt.splat %16 : index -> tensor<64xindex>
      %18 = arith.addi %14, %17 : tensor<64xindex>
      %19 = arith.index_cast %arg3 : i32 to index
      %20 = tt.splat %19 : index -> tensor<64xindex>
      %21 = arith.muli %18, %20 : tensor<64xindex>
      %22 = arith.addi %12, %21 : tensor<64xindex>
      %23 = tt.splat %c-16 : index -> tensor<64xindex>
      %24 = arith.addi %22, %23 : tensor<64xindex>
      %25 = tt.addptr %arg0, %24 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %26 = tt.splat %cst : f32 -> tensor<64xf32>
      %27 = affine.for %arg7 = -8 to 9 iter_args(%arg8 = %26) -> (tensor<64xf32>) {
        %28 = arith.subi %c8, %arg7 : index
        %29 = tt.addptr %arg2, %28 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %30 = tt.load %29 : !tt.ptr<f32> -> f32
        %31 = tt.splat %30 : f32 -> tensor<64xf32>
        %32 = tt.splat %c160 : index -> tensor<64xindex>
        %33 = arith.muli %14, %32 : tensor<64xindex>
        %34 = tt.splat %arg7 : index -> tensor<64xindex>
        %35 = arith.addi %7, %34 : tensor<64xindex>
        %36 = arith.addi %35, %4 : tensor<64xindex>
        %37 = arith.addi %33, %36 : tensor<64xindex>
        %38 = tt.addptr %2, %37 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
        %39 = tt.load %38 : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
        %40 = arith.mulf %31, %39 : tensor<64xf32>
        %41 = arith.addf %arg8, %40 : tensor<64xf32>
        affine.yield %41 : tensor<64xf32>
      }
      tt.store %25, %27 : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    }
    return
  }
}
