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
    %5 = arith.muli %1, %c256 : index
    %6 = tt.splat %5 : index -> tensor<256xindex>
    %7 = arith.addi %4, %6 : tensor<256xindex>
    %8 = tt.splat %2 : index -> tensor<256xindex>
    %9 = arith.cmpi slt, %7, %8 : tensor<256xindex>
    %10 = tt.addptr %arg3, %7 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %11 = tt.load %10 mask %9 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %12 = tt.addptr %arg1, %7 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %13 = tt.load %12 mask %9 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %14 = tt.addptr %arg2, %7 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %15 = tt.load %14 mask %9 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %16 = tt.addptr %arg0, %7 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %17 = tt.load %16 mask %9 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %18:3 = affine.for %arg6 = 1 to #map()[%3] iter_args(%arg7 = %13, %arg8 = %15, %arg9 = %17) -> (tensor<256xf32>, tensor<256xf32>, tensor<256xf32>) {
      %19 = arith.index_cast %arg6 : index to i32
      %20 = tt.splat %cst_4 : f32 -> tensor<256xf32>
      %21 = arith.divf %11, %20 : tensor<256xf32>
      %22 = tt.splat %cst_7 : f32 -> tensor<256xf32>
      %23 = arith.mulf %arg7, %22 : tensor<256xf32>
      %24 = tt.splat %cst : f32 -> tensor<256xf32>
      %25 = arith.mulf %21, %24 : tensor<256xf32>
      %26 = arith.addf %23, %25 : tensor<256xf32>
      %27 = arith.select %9, %26, %arg7 : tensor<256xi1>, tensor<256xf32>
      %28 = tt.splat %cst_6 : f32 -> tensor<256xf32>
      %29 = arith.mulf %arg8, %28 : tensor<256xf32>
      %30 = tt.splat %cst_0 : f32 -> tensor<256xf32>
      %31 = arith.mulf %21, %30 : tensor<256xf32>
      %32 = arith.mulf %31, %21 : tensor<256xf32>
      %33 = arith.addf %29, %32 : tensor<256xf32>
      %34 = arith.select %9, %33, %arg8 : tensor<256xi1>, tensor<256xf32>
      %35 = arith.sitofp %19 : i32 to f32
      %36 = math.powf %cst_7, %35 : f32
      %37 = arith.subf %cst_1, %36 : f32
      %38 = tt.splat %37 : f32 -> tensor<256xf32>
      %39 = arith.divf %27, %38 : tensor<256xf32>
      %40 = math.powf %cst_6, %35 : f32
      %41 = arith.subf %cst_1, %40 : f32
      %42 = tt.splat %41 : f32 -> tensor<256xf32>
      %43 = arith.divf %33, %42 : tensor<256xf32>
      %44 = tt.splat %cst_5 : f32 -> tensor<256xf32>
      %45 = arith.addf %43, %44 : tensor<256xf32>
      %46 = math.sqrt %45 : tensor<256xf32>
      %47 = arith.divf %39, %46 : tensor<256xf32>
      %48 = tt.splat %cst_2 : f32 -> tensor<256xf32>
      %49 = arith.mulf %arg9, %48 : tensor<256xf32>
      %50 = arith.addf %47, %49 : tensor<256xf32>
      %51 = tt.splat %cst_3 : f32 -> tensor<256xf32>
      %52 = arith.mulf %50, %51 : tensor<256xf32>
      %53 = arith.subf %arg9, %52 : tensor<256xf32>
      %54 = arith.select %9, %53, %arg9 : tensor<256xi1>, tensor<256xf32>
      affine.yield %27, %34, %54 : tensor<256xf32>, tensor<256xf32>, tensor<256xf32>
    }
    tt.store %12, %18#0 mask %9 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    tt.store %14, %18#1 mask %9 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    tt.store %16, %18#2 mask %9 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
