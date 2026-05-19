module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_sliced_k_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c32_i32 = arith.constant 32 : i32
    %c31_i32 = arith.constant 31 : i32
    %0 = arith.addi %arg4, %c31_i32 : i32
    %1 = arith.divsi %0, %c32_i32 : i32
    %2 = arith.addi %arg3, %c31_i32 : i32
    %3 = arith.divsi %2, %c32_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_sgemm_sliced_k_f32_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_sliced_k_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 32, 32>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_sgemm_sliced_k_f32} {
    %cst = arith.constant 0.000000e+00 : f32
    %c-32 = arith.constant -32 : index
    %c32 = arith.constant 32 : index
    %c31_i32 = arith.constant 31 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg4 : i32 to index
    %5 = arith.addi %arg5, %c31_i32 : i32
    %6 = arith.divsi %5, %c32_i32 : i32
    %7 = arith.index_cast %6 : i32 to index
    %8 = tt.make_range 0 to 32 : tensor<32xindex>
    %9 = tt.expand_dims %8, 1 : tensor<32xindex> -> tensor<32x1xindex>
    %10 = tt.broadcast %9 : tensor<32x1xindex> -> tensor<32x32xindex>
    %11 = tt.expand_dims %8, 0 : tensor<32xindex> -> tensor<1x32xindex>
    %12 = tt.broadcast %11 : tensor<1x32xindex> -> tensor<32x32xindex>
    %13 = tt.splat %c32 : index -> tensor<32x32xindex>
    %14 = tt.splat %cst : f32 -> tensor<32x32xf32>
    %15 = affine.for %arg6 = 0 to %7 iter_args(%arg7 = %14) -> (tensor<32x32xf32>) {
      %31 = tt.splat %1 : index -> tensor<32x32xindex>
      %32 = arith.muli %31, %13 : tensor<32x32xindex>
      %33 = arith.addi %10, %32 : tensor<32x32xindex>
      %34 = tt.splat %arg6 : index -> tensor<32x32xindex>
      %35 = arith.muli %34, %13 : tensor<32x32xindex>
      %36 = arith.addi %12, %35 : tensor<32x32xindex>
      %37 = tt.splat %4 : index -> tensor<32x32xindex>
      %38 = arith.muli %36, %37 : tensor<32x32xindex>
      %39 = arith.addi %33, %38 : tensor<32x32xindex>
      %40 = tt.addptr %arg1, %39 : !tt.ptr<f32>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f32>>
      %41 = tt.load %40 : tensor<32x32x!tt.ptr<f32>> -> tensor<32x32xf32>
      %42 = arith.addi %10, %35 : tensor<32x32xindex>
      %43 = tt.splat %3 : index -> tensor<32x32xindex>
      %44 = arith.muli %43, %13 : tensor<32x32xindex>
      %45 = arith.addi %12, %44 : tensor<32x32xindex>
      %46 = arith.index_cast %arg5 : i32 to index
      %47 = tt.splat %46 : index -> tensor<32x32xindex>
      %48 = arith.muli %45, %47 : tensor<32x32xindex>
      %49 = arith.addi %42, %48 : tensor<32x32xindex>
      %50 = tt.addptr %arg0, %49 : !tt.ptr<f32>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f32>>
      %51 = tt.load %50 : tensor<32x32x!tt.ptr<f32>> -> tensor<32x32xf32>
      %52 = tt.dot %41, %51, %arg7 : tensor<32x32xf32>, tensor<32x32xf32>, tensor<32x32xf32> -> tensor<32x32xf32>
      affine.yield %52 : tensor<32x32xf32>
    }
    %16 = arith.muli %1, %c32 : index
    %17 = tt.splat %16 : index -> tensor<32x32xindex>
    %18 = arith.addi %10, %17 : tensor<32x32xindex>
    %19 = arith.divsi %10, %13 : tensor<32x32xindex>
    %20 = tt.splat %c-32 : index -> tensor<32x32xindex>
    %21 = arith.muli %19, %20 : tensor<32x32xindex>
    %22 = arith.addi %18, %21 : tensor<32x32xindex>
    %23 = arith.muli %3, %c32 : index
    %24 = tt.splat %23 : index -> tensor<32x32xindex>
    %25 = arith.addi %12, %24 : tensor<32x32xindex>
    %26 = arith.addi %25, %19 : tensor<32x32xindex>
    %27 = tt.splat %4 : index -> tensor<32x32xindex>
    %28 = arith.muli %26, %27 : tensor<32x32xindex>
    %29 = arith.addi %22, %28 : tensor<32x32xindex>
    %30 = tt.addptr %arg2, %29 : !tt.ptr<f32>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f32>>
    tt.store %30, %15 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xf32>
    return
  }
}
