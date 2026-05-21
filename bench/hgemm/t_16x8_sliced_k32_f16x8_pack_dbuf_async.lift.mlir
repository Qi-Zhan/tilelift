module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf_async(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c128_i32 = arith.constant 128 : i32
    %c127_i32 = arith.constant 127 : i32
    %0 = arith.addi %arg4, %c127_i32 : i32
    %1 = arith.divsi %0, %c128_i32 : i32
    %2 = arith.addi %arg3, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f16>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f16>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f16>
      func.call @launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf_async_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<f16>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf_async_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 16, 8>, tile.block_threads = 128 : i64, tile.extracted_block, tile.source_func = @launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf_async} {
    %c128 = arith.constant 128 : index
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
    %6 = tt.splat %cst : f32 -> tensor<128x128xf32>
    %7 = arith.addi %arg5, %c15_i32 : i32
    %8 = arith.divsi %7, %c16_i32 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = affine.for %arg6 = 0 to %9 iter_args(%arg7 = %6) -> (tensor<128x128xf32>) {
      %27 = arith.muli %arg6, %c16 : index
      %28 = tt.make_range 0 to 128 : tensor<128xindex>
      %29 = tt.expand_dims %28, 1 : tensor<128xindex> -> tensor<128x1xindex>
      %30 = tt.broadcast %29 : tensor<128x1xindex> -> tensor<128x16xindex>
      %31 = tt.make_range 0 to 16 : tensor<16xindex>
      %32 = tt.expand_dims %31, 0 : tensor<16xindex> -> tensor<1x16xindex>
      %33 = tt.broadcast %32 : tensor<1x16xindex> -> tensor<128x16xindex>
      %34 = tt.expand_dims %31, 1 : tensor<16xindex> -> tensor<16x1xindex>
      %35 = tt.broadcast %34 : tensor<16x1xindex> -> tensor<16x128xindex>
      %36 = tt.expand_dims %28, 0 : tensor<128xindex> -> tensor<1x128xindex>
      %37 = tt.broadcast %36 : tensor<1x128xindex> -> tensor<16x128xindex>
      %38 = arith.muli %3, %c128 : index
      %39 = arith.muli %2, %c128 : index
      %40 = tt.splat %38 : index -> tensor<128x16xindex>
      %41 = arith.addi %30, %40 : tensor<128x16xindex>
      %42 = tt.splat %27 : index -> tensor<128x16xindex>
      %43 = arith.addi %33, %42 : tensor<128x16xindex>
      %44 = tt.splat %5 : index -> tensor<128x16xindex>
      %45 = arith.muli %41, %44 : tensor<128x16xindex>
      %46 = arith.addi %45, %43 : tensor<128x16xindex>
      %47 = tt.splat %27 : index -> tensor<16x128xindex>
      %48 = arith.addi %35, %47 : tensor<16x128xindex>
      %49 = tt.splat %39 : index -> tensor<16x128xindex>
      %50 = arith.addi %37, %49 : tensor<16x128xindex>
      %51 = tt.splat %4 : index -> tensor<16x128xindex>
      %52 = arith.muli %48, %51 : tensor<16x128xindex>
      %53 = arith.addi %52, %50 : tensor<16x128xindex>
      %54 = tt.addptr %arg0, %46 : !tt.ptr<f16>, tensor<128x16xindex> -> tensor<128x16x!tt.ptr<f16>>
      %55 = tt.load %54 : tensor<128x16x!tt.ptr<f16>> -> tensor<128x16xf16>
      %56 = tt.addptr %arg1, %53 : !tt.ptr<f16>, tensor<16x128xindex> -> tensor<16x128x!tt.ptr<f16>>
      %57 = tt.load %56 : tensor<16x128x!tt.ptr<f16>> -> tensor<16x128xf16>
      %58 = tt.dot %55, %57, %arg7 : tensor<128x16xf16>, tensor<16x128xf16>, tensor<128x128xf32> -> tensor<128x128xf32>
      affine.yield %58 : tensor<128x128xf32>
    }
    %11 = tt.make_range 0 to 128 : tensor<128xindex>
    %12 = tt.expand_dims %11, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %13 = tt.broadcast %12 : tensor<128x1xindex> -> tensor<128x128xindex>
    %14 = tt.expand_dims %11, 0 : tensor<128xindex> -> tensor<1x128xindex>
    %15 = tt.broadcast %14 : tensor<1x128xindex> -> tensor<128x128xindex>
    %16 = arith.muli %3, %c128 : index
    %17 = arith.muli %2, %c128 : index
    %18 = tt.splat %16 : index -> tensor<128x128xindex>
    %19 = arith.addi %13, %18 : tensor<128x128xindex>
    %20 = tt.splat %17 : index -> tensor<128x128xindex>
    %21 = arith.addi %15, %20 : tensor<128x128xindex>
    %22 = tt.splat %4 : index -> tensor<128x128xindex>
    %23 = arith.muli %19, %22 : tensor<128x128xindex>
    %24 = arith.addi %23, %21 : tensor<128x128xindex>
    %25 = tt.addptr %arg2, %24 : !tt.ptr<f16>, tensor<128x128xindex> -> tensor<128x128x!tt.ptr<f16>>
    %26 = arith.truncf %10 : tensor<128x128xf32> to tensor<128x128xf16>
    tt.store %25, %26 : tensor<128x128x!tt.ptr<f16>>, tensor<128x128xf16>
    return
  }
}
