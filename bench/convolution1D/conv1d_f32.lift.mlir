module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution1d_conv1d_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1024_i32 = arith.constant 1024 : i32
    %0 = arith.divsi %arg3, %c1024_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_convolution1d_conv1d_f32_block(%2, %3, %4, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_convolution1d_conv1d_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_convolution1d_conv1d_f32} {
    %c1024 = arith.constant 1024 : index
    %c-1 = arith.constant -1 : index
    %cst = arith.constant 0.000000e+00 : f32
    %c2_i32 = arith.constant 2 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i32 to index
    %3 = arith.divsi %arg4, %c2_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.index_cast %arg4 : i32 to index
    %6 = tt.make_range 0 to 1024 : tensor<1024xindex>
    %7 = tt.splat %cst : f32 -> tensor<1024xf32>
    %8 = affine.for %arg6 = 0 to %5 iter_args(%arg7 = %7) -> (tensor<1024xf32>) {
      %13 = tt.splat %arg6 : index -> tensor<1024xindex>
      %14 = tt.splat %4 : index -> tensor<1024xindex>
      %15 = tt.splat %2 : index -> tensor<1024xindex>
      %16 = tt.splat %1 : index -> tensor<1024xindex>
      %17 = tt.mask "(d0, d1)[s0, s1, s2] : (d0 + d1 + s2 * 1024 - s0 >= 0, -d0 - d1 - s2 * 1024 + s0 + s1 - 1 >= 0)"(%13, %6, %14, %15, %16) : (tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>) -> tensor<1024xi1>
      %18 = arith.addi %13, %6 : tensor<1024xindex>
      %19 = arith.muli %4, %c-1 : index
      %20 = tt.splat %19 : index -> tensor<1024xindex>
      %21 = arith.addi %18, %20 : tensor<1024xindex>
      %22 = arith.muli %1, %c1024 : index
      %23 = tt.splat %22 : index -> tensor<1024xindex>
      %24 = arith.addi %21, %23 : tensor<1024xindex>
      %25 = tt.addptr %arg0, %24 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      %26 = tt.load %25 mask %17 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %27 = tt.addptr %arg2, %arg6 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %28 = tt.splat %27 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
      %29 = tt.load %28 mask %17 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %30 = arith.mulf %26, %29 : tensor<1024xf32>
      %31 = arith.select %17, %30, %7 : tensor<1024xi1>, tensor<1024xf32>
      %32 = arith.addf %arg7, %31 : tensor<1024xf32>
      affine.yield %32 : tensor<1024xf32>
    }
    %9 = arith.muli %1, %c1024 : index
    %10 = tt.splat %9 : index -> tensor<1024xindex>
    %11 = arith.addi %6, %10 : tensor<1024xindex>
    %12 = tt.addptr %arg1, %11 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    tt.store %12, %8 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    return
  }
}
