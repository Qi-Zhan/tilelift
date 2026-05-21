module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c63_i32 = arith.constant 63 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = arith.addi %arg4, %c63_i32 : i32
    %1 = arith.divsi %0, %c64_i32 : i32
    %2 = arith.addi %arg3, %c63_i32 : i32
    %3 = arith.divsi %2, %c64_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 16, 8>, tile.block_threads = 128 : i64, tile.extracted_block, tile.source_func = @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async} {
    %c64 = arith.constant 64 : index
    %c16 = arith.constant 16 : index
    %c16_i32 = arith.constant 16 : i32
    %c15_i32 = arith.constant 15 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.index_cast %0 : i32 to index
    %3 = arith.index_cast %1 : i32 to index
    %4 = arith.index_cast %arg4 : i32 to index
    %5 = arith.index_cast %arg5 : i32 to index
    %6 = tt.splat %cst : f32 -> tensor<64x64xf32>
    %7 = arith.addi %arg5, %c15_i32 : i32
    %8 = arith.divsi %7, %c16_i32 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = affine.for %arg6 = 0 to %9 iter_args(%arg7 = %6) -> (tensor<64x64xf32>) {
      %26 = arith.muli %arg6, %c16 : index
      %27 = tt.make_range 0 to 64 : tensor<64xindex>
      %28 = tt.expand_dims %27, 1 : tensor<64xindex> -> tensor<64x1xindex>
      %29 = tt.broadcast %28 : tensor<64x1xindex> -> tensor<64x16xindex>
      %30 = tt.make_range 0 to 16 : tensor<16xindex>
      %31 = tt.expand_dims %30, 0 : tensor<16xindex> -> tensor<1x16xindex>
      %32 = tt.broadcast %31 : tensor<1x16xindex> -> tensor<64x16xindex>
      %33 = tt.expand_dims %30, 1 : tensor<16xindex> -> tensor<16x1xindex>
      %34 = tt.broadcast %33 : tensor<16x1xindex> -> tensor<16x64xindex>
      %35 = tt.expand_dims %27, 0 : tensor<64xindex> -> tensor<1x64xindex>
      %36 = tt.broadcast %35 : tensor<1x64xindex> -> tensor<16x64xindex>
      %37 = arith.muli %3, %c64 : index
      %38 = arith.muli %2, %c64 : index
      %39 = tt.splat %37 : index -> tensor<64x16xindex>
      %40 = arith.addi %29, %39 : tensor<64x16xindex>
      %41 = tt.splat %26 : index -> tensor<64x16xindex>
      %42 = arith.addi %32, %41 : tensor<64x16xindex>
      %43 = tt.splat %5 : index -> tensor<64x16xindex>
      %44 = arith.muli %40, %43 : tensor<64x16xindex>
      %45 = arith.addi %44, %42 : tensor<64x16xindex>
      %46 = tt.splat %26 : index -> tensor<16x64xindex>
      %47 = arith.addi %34, %46 : tensor<16x64xindex>
      %48 = tt.splat %38 : index -> tensor<16x64xindex>
      %49 = arith.addi %36, %48 : tensor<16x64xindex>
      %50 = tt.splat %4 : index -> tensor<16x64xindex>
      %51 = arith.muli %47, %50 : tensor<16x64xindex>
      %52 = arith.addi %51, %49 : tensor<16x64xindex>
      %53 = tt.addptr %arg0, %45 : !tt.ptr<f32>, tensor<64x16xindex> -> tensor<64x16x!tt.ptr<f32>>
      %54 = tt.load %53 : tensor<64x16x!tt.ptr<f32>> -> tensor<64x16xf32>
      %55 = tt.addptr %arg1, %52 : !tt.ptr<f32>, tensor<16x64xindex> -> tensor<16x64x!tt.ptr<f32>>
      %56 = tt.load %55 : tensor<16x64x!tt.ptr<f32>> -> tensor<16x64xf32>
      %57 = tt.dot %54, %56, %arg7 : tensor<64x16xf32>, tensor<16x64xf32>, tensor<64x64xf32> -> tensor<64x64xf32>
      affine.yield %57 : tensor<64x64xf32>
    }
    %11 = tt.make_range 0 to 64 : tensor<64xindex>
    %12 = tt.expand_dims %11, 1 : tensor<64xindex> -> tensor<64x1xindex>
    %13 = tt.broadcast %12 : tensor<64x1xindex> -> tensor<64x64xindex>
    %14 = tt.expand_dims %11, 0 : tensor<64xindex> -> tensor<1x64xindex>
    %15 = tt.broadcast %14 : tensor<1x64xindex> -> tensor<64x64xindex>
    %16 = arith.muli %3, %c64 : index
    %17 = arith.muli %2, %c64 : index
    %18 = tt.splat %16 : index -> tensor<64x64xindex>
    %19 = arith.addi %13, %18 : tensor<64x64xindex>
    %20 = tt.splat %17 : index -> tensor<64x64xindex>
    %21 = arith.addi %15, %20 : tensor<64x64xindex>
    %22 = tt.splat %4 : index -> tensor<64x64xindex>
    %23 = arith.muli %19, %22 : tensor<64x64xindex>
    %24 = arith.addi %23, %21 : tensor<64x64xindex>
    %25 = tt.addptr %arg2, %24 : !tt.ptr<f32>, tensor<64x64xindex> -> tensor<64x64x!tt.ptr<f32>>
    tt.store %25, %10 : tensor<64x64x!tt.ptr<f32>>, tensor<64x64xf32>
    return
  }
}
