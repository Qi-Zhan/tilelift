module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1024_i32 = arith.constant 1024 : i32
    %0 = arith.divsi %arg3, %c1024_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32_block(%2, %3, %4, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32} {
    %true = arith.constant true
    %c-1 = arith.constant -1 : index
    %c1024 = arith.constant 1024 : index
    %c1024_i32 = arith.constant 1024 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %false = arith.constant false
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i32 to index
    %3 = arith.divsi %arg4, %c2_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.index_cast %arg4 : i32 to index
    %6 = arith.muli %0, %c1024_i32 : i32
    %7 = arith.addi %0, %c1_i32 : i32
    %8 = arith.muli %7, %c1024_i32 : i32
    %9 = tt.make_range 0 to 1024 : tensor<1024xindex>
    %10 = arith.index_cast %9 : tensor<1024xindex> to tensor<1024xi32>
    %11 = tt.splat %6 : i32 -> tensor<1024xi32>
    %12 = arith.addi %10, %11 : tensor<1024xi32>
    %13 = tt.splat %3 : i32 -> tensor<1024xi32>
    %14 = arith.subi %12, %13 : tensor<1024xi32>
    %15 = tt.splat %cst : f32 -> tensor<1024xf32>
    %16 = affine.for %arg6 = 0 to %5 iter_args(%arg7 = %15) -> (tensor<1024xf32>) {
      %21 = arith.index_cast %arg6 : index to i32
      %22 = tt.splat %21 : i32 -> tensor<1024xi32>
      %23 = arith.addi %14, %22 : tensor<1024xi32>
      %24 = arith.muli %1, %c1024 : index
      %25 = tt.splat %24 : index -> tensor<1024xindex>
      %26 = arith.addi %9, %25 : tensor<1024xindex>
      %27 = tt.splat %arg6 : index -> tensor<1024xindex>
      %28 = arith.addi %26, %27 : tensor<1024xindex>
      %29 = tt.splat %4 : index -> tensor<1024xindex>
      %30 = arith.cmpi sle, %29, %28 : tensor<1024xindex>
      %31 = arith.addi %2, %4 : index
      %32 = tt.splat %31 : index -> tensor<1024xindex>
      %33 = arith.cmpi slt, %28, %32 : tensor<1024xindex>
      %34 = arith.andi %30, %33 : tensor<1024xi1>
      %35 = arith.addi %9, %27 : tensor<1024xindex>
      %36 = arith.cmpi sle, %29, %35 : tensor<1024xindex>
      %37 = tt.splat %8 : i32 -> tensor<1024xi32>
      %38 = arith.cmpi slt, %23, %37 : tensor<1024xi32>
      %39 = tt.splat %false : i1 -> tensor<1024xi1>
      %40 = arith.select %36, %38, %39 : tensor<1024xi1>, tensor<1024xi1>
      %41 = arith.andi %34, %40 : tensor<1024xi1>
      %42 = arith.muli %4, %c-1 : index
      %43 = tt.splat %42 : index -> tensor<1024xindex>
      %44 = arith.addi %26, %43 : tensor<1024xindex>
      %45 = arith.addi %44, %27 : tensor<1024xindex>
      %46 = tt.addptr %arg0, %45 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      %47 = tt.load %46 mask %41 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %48 = tt.addptr %arg2, %arg6 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %49 = tt.splat %48 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
      %50 = tt.load %49 mask %41 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %51 = arith.mulf %47, %50 : tensor<1024xf32>
      %52 = arith.addf %arg7, %51 : tensor<1024xf32>
      %53 = tt.splat %true : i1 -> tensor<1024xi1>
      %54 = arith.xori %40, %53 : tensor<1024xi1>
      %55 = arith.andi %34, %54 : tensor<1024xi1>
      %56 = tt.load %46 mask %55 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %57 = tt.load %49 mask %55 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %58 = arith.mulf %56, %57 : tensor<1024xf32>
      %59 = arith.addf %arg7, %58 : tensor<1024xf32>
      %60 = arith.select %40, %52, %59 : tensor<1024xi1>, tensor<1024xf32>
      %61 = arith.select %34, %60, %arg7 : tensor<1024xi1>, tensor<1024xf32>
      affine.yield %61 : tensor<1024xf32>
    }
    %17 = arith.muli %1, %c1024 : index
    %18 = tt.splat %17 : index -> tensor<1024xindex>
    %19 = arith.addi %9, %18 : tensor<1024xindex>
    %20 = tt.addptr %arg1, %19 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    tt.store %20, %16 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    return
  }
}
