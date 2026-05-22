module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution1d_conv1d_tiled_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1024_i32 = arith.constant 1024 : i32
    %0 = arith.divsi %arg3, %c1024_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_convolution1d_conv1d_tiled_f32_block(%2, %3, %4, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_convolution1d_conv1d_tiled_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_convolution1d_conv1d_tiled_f32} {
    %c-1 = arith.constant -1 : index
    %c-1024 = arith.constant -1024 : index
    %c1023 = arith.constant 1023 : index
    %c1024 = arith.constant 1024 : index
    %c2_i32 = arith.constant 2 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i32 to index
    %3 = arith.divsi %arg4, %c2_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.subi %c1024_i32, %3 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.index_cast %arg4 : i32 to index
    %8 = tt.make_ptr {tile.alloc_shape = array<i64: 1>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %9 = tt.make_range 0 to 1024 : tensor<1024xindex>
    %10 = arith.index_cast %9 : tensor<1024xindex> to tensor<1024xi32>
    %11 = tt.splat %5 : i32 -> tensor<1024xi32>
    %12 = arith.cmpi uge, %10, %11 : tensor<1024xi32>
    %13 = arith.muli %1, %c1024 : index
    %14 = tt.splat %13 : index -> tensor<1024xindex>
    %15 = arith.addi %9, %14 : tensor<1024xindex>
    %16 = tt.splat %c1023 : index -> tensor<1024xindex>
    %17 = arith.cmpi sle, %15, %16 : tensor<1024xindex>
    %18 = tt.splat %c-1024 : index -> tensor<1024xindex>
    %19 = arith.addi %15, %18 : tensor<1024xindex>
    %20 = tt.addptr %arg0, %19 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    %21 = tt.load %20 mask %12 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
    %22 = tt.splat %cst : f32 -> tensor<1024xf32>
    %23 = arith.select %17, %22, %21 : tensor<1024xi1>, tensor<1024xf32>
    %24 = arith.muli %6, %c-1 : index
    %25 = tt.splat %24 : index -> tensor<1024xindex>
    %26 = arith.addi %9, %25 : tensor<1024xindex>
    %27 = tt.addptr %8, %26 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    tt.store %27, %23 mask %12 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    %28 = tt.addptr %arg0, %15 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    %29 = tt.load %28 : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
    %30 = tt.splat %4 : index -> tensor<1024xindex>
    %31 = arith.addi %9, %30 : tensor<1024xindex>
    %32 = tt.addptr %8, %31 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    tt.store %32, %29 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    %33 = tt.splat %3 : i32 -> tensor<1024xi32>
    %34 = arith.cmpi ult, %10, %33 : tensor<1024xi32>
    %35 = tt.splat %c1024 : index -> tensor<1024xindex>
    %36 = arith.addi %15, %35 : tensor<1024xindex>
    %37 = tt.splat %2 : index -> tensor<1024xindex>
    %38 = arith.cmpi sle, %37, %36 : tensor<1024xindex>
    %39 = tt.addptr %arg0, %36 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    %40 = tt.load %39 mask %34 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
    %41 = arith.select %38, %22, %40 : tensor<1024xi1>, tensor<1024xf32>
    %42 = arith.addi %31, %35 : tensor<1024xindex>
    %43 = tt.addptr %8, %42 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    tt.store %43, %41 mask %34 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    %44 = affine.for %arg6 = 0 to %7 iter_args(%arg7 = %22) -> (tensor<1024xf32>) {
      %46 = tt.splat %arg6 : index -> tensor<1024xindex>
      %47 = arith.addi %9, %46 : tensor<1024xindex>
      %48 = tt.addptr %8, %47 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      %49 = tt.load %48 : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %50 = tt.addptr %arg2, %arg6 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %51 = tt.load %50 : !tt.ptr<f32> -> f32
      %52 = tt.splat %51 : f32 -> tensor<1024xf32>
      %53 = arith.mulf %49, %52 : tensor<1024xf32>
      %54 = arith.addf %arg7, %53 : tensor<1024xf32>
      affine.yield %54 : tensor<1024xf32>
    }
    %45 = tt.addptr %arg1, %15 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    tt.store %45, %44 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    return
  }
}
