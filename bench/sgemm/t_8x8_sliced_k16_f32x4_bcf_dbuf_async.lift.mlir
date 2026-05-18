#map = affine_map<()[s0] -> (s0 + 4)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c127_i32 = arith.constant 127 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.addi %arg4, %c127_i32 : i32
    %1 = arith.divsi %0, %c128_i32 : i32
    %2 = arith.addi %arg3, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async} {
    %c7 = arith.constant 7 : index
    %c6 = arith.constant 6 : index
    %c5 = arith.constant 5 : index
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c4_i64 = arith.constant 4 : i64
    %c128_i32 = arith.constant 128 : i32
    %c1 = arith.constant 1 : index
    %c64_i32 = arith.constant 64 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %1, %c128_i32 : i32
    %3 = arith.muli %0, %c128_i32 : i32
    %4 = arith.addi %2, %c64_i32 : i32
    %5 = tt.make_range 0 to 16 : tensor<16xindex>
    %6 = tt.expand_dims %5, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %7 = tt.broadcast %6 : tensor<16x1xindex> -> tensor<16x16xindex>
    %8 = tt.expand_dims %5, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %9 = tt.broadcast %8 : tensor<1x16xindex> -> tensor<16x16xindex>
    %10 = arith.index_cast %7 : tensor<16x16xindex> to tensor<16x16xi32>
    %11 = arith.index_cast %9 : tensor<16x16xindex> to tensor<16x16xi32>
    %12 = tt.splat %cst : f32 -> tensor<16x16xf32>
    %13 = tt.expand_dims %12, 2 : tensor<16x16xf32> -> tensor<16x16x1xf32>
    %14 = tt.expand_dims %13, 3 : tensor<16x16x1xf32> -> tensor<16x16x1x1xf32>
    %15 = tt.broadcast %14 : tensor<16x16x1x1xf32> -> tensor<16x16x8x8xf32>
    %16 = tt.splat %c2_i32 : i32 -> tensor<16x16xi32>
    %17 = tt.splat %c8_i32 : i32 -> tensor<16x16xi32>
    %18 = tt.splat %2 : i32 -> tensor<16x16xi32>
    %19 = tt.splat %3 : i32 -> tensor<16x16xi32>
    %20 = tt.splat %arg4 : i32 -> tensor<16x16xi32>
    %21 = arith.muli %11, %17 : tensor<16x16xi32>
    %22 = arith.divsi %21, %16 : tensor<16x16xi32>
    %23 = tt.splat %c4 : index -> tensor<16x16xindex>
    %24 = tt.splat %c64_i32 : i32 -> tensor<16x16xi32>
    %25 = arith.muli %10, %17 : tensor<16x16xi32>
    %26 = arith.divsi %25, %16 : tensor<16x16xi32>
    %27 = arith.addi %18, %22 : tensor<16x16xi32>
    %28 = arith.addi %19, %26 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 4 {
      %31 = arith.index_cast %arg6 : index to i32
      %32 = tt.splat %31 : i32 -> tensor<16x16xi32>
      %33 = arith.addi %27, %32 : tensor<16x16xi32>
      %34 = arith.muli %33, %20 : tensor<16x16xi32>
      %35 = arith.addi %34, %28 : tensor<16x16xi32>
      %36 = arith.index_cast %35 : tensor<16x16xi32> to tensor<16x16xindex>
      %37 = arith.muli %36, %23 : tensor<16x16xindex>
      %38 = arith.index_cast %37 : tensor<16x16xindex> to tensor<16x16xi64>
      %39 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %40 = arith.divsi %38, %39 : tensor<16x16xi64>
      %41 = tt.addptr %arg2, %40 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %42 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      tt.store %41, %42 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %43 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %44 = tt.addptr %41, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %44, %43 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %45 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %46 = tt.addptr %41, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %46, %45 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %47 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %48 = tt.addptr %41, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %48, %47 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %49 = arith.addi %35, %24 : tensor<16x16xi32>
      %50 = arith.index_cast %49 : tensor<16x16xi32> to tensor<16x16xindex>
      %51 = arith.muli %50, %23 : tensor<16x16xindex>
      %52 = arith.index_cast %51 : tensor<16x16xindex> to tensor<16x16xi64>
      %53 = arith.divsi %52, %39 : tensor<16x16xi64>
      %54 = tt.addptr %arg2, %53 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %55 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      tt.store %54, %55 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %56 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %57 = tt.addptr %54, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %57, %56 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %58 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %59 = tt.addptr %54, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %59, %58 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %60 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %61 = tt.addptr %54, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %61, %60 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    %29 = tt.splat %4 : i32 -> tensor<16x16xi32>
    %30 = arith.addi %29, %22 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 4 {
      %31 = arith.index_cast %arg6 : index to i32
      %32 = tt.splat %31 : i32 -> tensor<16x16xi32>
      %33 = arith.addi %30, %32 : tensor<16x16xi32>
      %34 = arith.muli %33, %20 : tensor<16x16xi32>
      %35 = arith.addi %34, %28 : tensor<16x16xi32>
      %36 = arith.index_cast %35 : tensor<16x16xi32> to tensor<16x16xindex>
      %37 = arith.muli %36, %23 : tensor<16x16xindex>
      %38 = arith.index_cast %37 : tensor<16x16xindex> to tensor<16x16xi64>
      %39 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %40 = arith.divsi %38, %39 : tensor<16x16xi64>
      %41 = tt.addptr %arg2, %40 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %42 = affine.apply #map()[%arg6]
      %43 = tt.extract %15[%42, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      tt.store %41, %43 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %44 = tt.extract %15[%42, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %45 = tt.addptr %41, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %45, %44 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %46 = tt.extract %15[%42, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %47 = tt.addptr %41, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %47, %46 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %48 = tt.extract %15[%42, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %49 = tt.addptr %41, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %49, %48 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %50 = arith.addi %35, %24 : tensor<16x16xi32>
      %51 = arith.index_cast %50 : tensor<16x16xi32> to tensor<16x16xindex>
      %52 = arith.muli %51, %23 : tensor<16x16xindex>
      %53 = arith.index_cast %52 : tensor<16x16xindex> to tensor<16x16xi64>
      %54 = arith.divsi %53, %39 : tensor<16x16xi64>
      %55 = tt.addptr %arg2, %54 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %56 = tt.extract %15[%42, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      tt.store %55, %56 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %57 = tt.extract %15[%42, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %58 = tt.addptr %55, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %58, %57 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %59 = tt.extract %15[%42, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %60 = tt.addptr %55, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %60, %59 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %61 = tt.extract %15[%42, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %62 = tt.addptr %55, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %62, %61 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    return
  }
}
