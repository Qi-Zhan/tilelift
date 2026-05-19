#map = affine_map<()[s0] -> (s0 + 1)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_adam_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %0 = arith.addi %arg4, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%2)) {
      %3 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %5 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      func.call @launch_hecbench_master_adam_f32_block(%3, %4, %5, %6, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_adam_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_adam_f32} {
    %c256 = arith.constant 256 : index
    %cst = arith.constant 0.100000024 : f32
    %cst_0 = arith.constant 9.99987125E-4 : f32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %cst_2 = arith.constant 5.000000e-01 : f32
    %cst_3 = arith.constant 1.000000e-03 : f32
    %cst_4 = arith.constant 2.560000e+02 : f32
    %cst_5 = arith.constant 9.99999993E-9 : f32
    %cst_6 = arith.constant 9.990000e-01 : f32
    %cst_7 = arith.constant 0.899999976 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg4 : i32 to index
    %3 = arith.index_cast %arg5 : i32 to index
    %4 = tt.make_range 0 to 256 : tensor<256xindex>
    %5 = tt.splat %2 : index -> tensor<256xindex>
    %6 = tt.splat %1 : index -> tensor<256xindex>
    %7 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%4, %5, %6) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %8 = arith.muli %1, %c256 : index
    %9 = tt.splat %8 : index -> tensor<256xindex>
    %10 = arith.addi %4, %9 : tensor<256xindex>
    %11 = tt.addptr %arg3, %10 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %12 = tt.load %11 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %13 = tt.addptr %arg1, %10 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %14 = tt.load %13 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %15 = tt.addptr %arg2, %10 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %16 = tt.load %15 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %17 = tt.addptr %arg0, %10 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %18 = tt.load %17 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %19:3 = affine.for %arg6 = 1 to #map()[%3] iter_args(%arg7 = %14, %arg8 = %16, %arg9 = %18) -> (tensor<256xf32>, tensor<256xf32>, tensor<256xf32>) {
      %20 = arith.index_cast %arg6 : index to i32
      %21 = tt.splat %cst_4 : f32 -> tensor<256xf32>
      %22 = arith.divf %12, %21 : tensor<256xf32>
      %23 = tt.splat %cst_7 : f32 -> tensor<256xf32>
      %24 = arith.mulf %arg7, %23 : tensor<256xf32>
      %25 = tt.splat %cst : f32 -> tensor<256xf32>
      %26 = arith.mulf %22, %25 : tensor<256xf32>
      %27 = arith.addf %24, %26 : tensor<256xf32>
      %28 = arith.select %7, %27, %arg7 : tensor<256xi1>, tensor<256xf32>
      %29 = tt.splat %cst_6 : f32 -> tensor<256xf32>
      %30 = arith.mulf %arg8, %29 : tensor<256xf32>
      %31 = tt.splat %cst_0 : f32 -> tensor<256xf32>
      %32 = arith.mulf %22, %31 : tensor<256xf32>
      %33 = arith.mulf %32, %22 : tensor<256xf32>
      %34 = arith.addf %30, %33 : tensor<256xf32>
      %35 = arith.select %7, %34, %arg8 : tensor<256xi1>, tensor<256xf32>
      %36 = arith.sitofp %20 : i32 to f32
      %37 = math.powf %cst_7, %36 : f32
      %38 = arith.subf %cst_1, %37 : f32
      %39 = tt.splat %38 : f32 -> tensor<256xf32>
      %40 = arith.divf %28, %39 : tensor<256xf32>
      %41 = math.powf %cst_6, %36 : f32
      %42 = arith.subf %cst_1, %41 : f32
      %43 = tt.splat %42 : f32 -> tensor<256xf32>
      %44 = arith.divf %34, %43 : tensor<256xf32>
      %45 = tt.splat %cst_5 : f32 -> tensor<256xf32>
      %46 = arith.addf %44, %45 : tensor<256xf32>
      %47 = math.sqrt %46 : tensor<256xf32>
      %48 = arith.divf %40, %47 : tensor<256xf32>
      %49 = tt.splat %cst_2 : f32 -> tensor<256xf32>
      %50 = arith.mulf %arg9, %49 : tensor<256xf32>
      %51 = arith.addf %48, %50 : tensor<256xf32>
      %52 = tt.splat %cst_3 : f32 -> tensor<256xf32>
      %53 = arith.mulf %51, %52 : tensor<256xf32>
      %54 = arith.subf %arg9, %53 : tensor<256xf32>
      %55 = arith.select %7, %54, %arg9 : tensor<256xi1>, tensor<256xf32>
      affine.yield %28, %35, %55 : tensor<256xf32>, tensor<256xf32>, tensor<256xf32>
    }
    tt.store %13, %19#0 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    tt.store %15, %19#1 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    tt.store %17, %19#2 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
