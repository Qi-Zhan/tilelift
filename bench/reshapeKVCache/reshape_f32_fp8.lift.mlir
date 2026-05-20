module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  llvm.mlir.global internal constant @str3("uint8_t scaled_vec_conversion(const float &, const float, const __nv_fp8_interpretation_t)\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @str2("Tout scaled_convert(const Tin &, const float) [Tout = unsigned char, Tin = float, kv_dt = Fp8KVCacheDataType::kFp8E4M3]\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @str1("bench/reshapeKVCache/utils.h\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @str0("false\00") {addr_space = 0 : i32}
  func.func @launch_hecbench_master_reshape_kv_cache_f32_fp8(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xi8>, %arg3: memref<?xi8>, %arg4: memref<?xi64>, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: f32, %arg11: f32) attributes {llvm.linkage = #llvm.linkage<external>} {
    affine.parallel (%arg12) = (0) to (1024) {
      %0 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %1 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 2 : i32} : <i8>
      %3 = tt.make_ptr {tile.source_arg = 3 : i32} : <i8>
      %4 = tt.make_ptr {tile.source_arg = 4 : i32} : <i64>
      func.call @launch_hecbench_master_reshape_kv_cache_f32_fp8_block(%0, %1, %2, %3, %4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<i8>, !tt.ptr<i8>, !tt.ptr<i64>, i32, i32, i32, i32, i32, f32, f32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_reshape_kv_cache_f32_fp8_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<i8>, %arg3: !tt.ptr<i8>, %arg4: !tt.ptr<i64>, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: f32, %arg11: f32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 512>, tile.block_threads = 512 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_reshape_kv_cache_f32_fp8} {
    %cst = arith.constant 1.638400e+04 : f32
    %c4096 = arith.constant 4096 : index
    %c8 = arith.constant 8 : index
    %c0_i64 = arith.constant 0 : i64
    %c1139802112_i32 = arith.constant 1139802112 : i32
    %c-2147483648_i32 = arith.constant -2147483648 : i32
    %c127_i8 = arith.constant 127 : i8
    %c1015021568_i32 = arith.constant 1015021568 : i32
    %c20_i32 = arith.constant 20 : i32
    %c1_i32 = arith.constant 1 : i32
    %c24_i32 = arith.constant 24 : i32
    %c-1006108673_i32 = arith.constant -1006108673 : i32
    %c-1182793728_i32 = arith.constant -1182793728 : i32
    %c16_i32 = arith.constant 16 : i32
    %c512_i32 = arith.constant 512 : i32
    %c32_i64 = arith.constant 32 : i64
    %c8_i64 = arith.constant 8 : i64
    %c32 = arith.constant 32 : index
    %c256_i32 = arith.constant 256 : i32
    %c4096_i32 = arith.constant 4096 : i32
    %c131072_i64 = arith.constant 131072 : i64
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.addptr %arg4, %1 : !tt.ptr<i64>, index -> !tt.ptr<i64>
    %3 = tt.load %2 : !tt.ptr<i64> -> i64
    %4 = arith.cmpi sge, %3, %c0_i64 : i64
    %5 = arith.divsi %3, %c32_i64 : i64
    %6 = arith.remsi %3, %c32_i64 : i64
    %7 = arith.muli %6, %c8_i64 : i64
    %8 = arith.index_cast %7 : i64 to index
    %9 = arith.index_cast %6 : i64 to index
    %10 = arith.muli %5, %c131072_i64 : i64
    %11 = arith.index_cast %10 : i64 to index
    %12 = tt.make_range 0 to 512 : tensor<512xindex>
    %13 = arith.index_cast %12 : tensor<512xindex> to tensor<512xi32>
    %14 = tt.splat %c16_i32 : i32 -> tensor<512xi32>
    %15 = arith.divsi %13, %14 : tensor<512xi32>
    %16 = tt.splat %c4096_i32 : i32 -> tensor<512xi32>
    %17 = arith.muli %15, %16 : tensor<512xi32>
    %18 = arith.index_cast %17 : tensor<512xi32> to tensor<512xindex>
    %19 = arith.remsi %13, %14 : tensor<512xi32>
    %20 = tt.splat %c256_i32 : i32 -> tensor<512xi32>
    %21 = arith.muli %19, %20 : tensor<512xi32>
    %22 = arith.index_cast %21 : tensor<512xi32> to tensor<512xindex>
    %23 = tt.splat %c512_i32 : i32 -> tensor<512xi32>
    %24 = arith.cmpi slt, %13, %23 : tensor<512xi32>
    %25 = tt.splat %4 : i1 -> tensor<512xi1>
    %26 = arith.andi %25, %24 : tensor<512xi1>
    %27 = tt.make_range 0 to 8 : tensor<8xindex>
    %28 = tt.expand_dims %27, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %29 = tt.broadcast %28 : tensor<1x8xindex> -> tensor<512x8xindex>
    %30 = tt.splat %8 : index -> tensor<512x8xindex>
    %31 = arith.addi %29, %30 : tensor<512x8xindex>
    %32 = tt.expand_dims %22, 1 : tensor<512xindex> -> tensor<512x1xindex>
    %33 = tt.broadcast %32 : tensor<512x1xindex> -> tensor<512x8xindex>
    %34 = arith.addi %31, %33 : tensor<512x8xindex>
    %35 = tt.expand_dims %18, 1 : tensor<512xindex> -> tensor<512x1xindex>
    %36 = tt.broadcast %35 : tensor<512x1xindex> -> tensor<512x8xindex>
    %37 = arith.addi %34, %36 : tensor<512x8xindex>
    %38 = tt.splat %11 : index -> tensor<512x8xindex>
    %39 = arith.addi %37, %38 : tensor<512x8xindex>
    %40 = tt.addptr %arg2, %39 : !tt.ptr<i8>, tensor<512x8xindex> -> tensor<512x8x!tt.ptr<i8>>
    %41 = tt.expand_dims %12, 1 : tensor<512xindex> -> tensor<512x1xindex>
    %42 = tt.broadcast %41 : tensor<512x1xindex> -> tensor<512x8xindex>
    %43 = tt.splat %c8 : index -> tensor<512x8xindex>
    %44 = arith.muli %42, %43 : tensor<512x8xindex>
    %45 = tt.splat %1 : index -> tensor<512x8xindex>
    %46 = tt.splat %c4096 : index -> tensor<512x8xindex>
    %47 = arith.muli %45, %46 : tensor<512x8xindex>
    %48 = arith.addi %44, %47 : tensor<512x8xindex>
    %49 = arith.addi %48, %29 : tensor<512x8xindex>
    %50 = tt.addptr %arg0, %49 : !tt.ptr<f32>, tensor<512x8xindex> -> tensor<512x8x!tt.ptr<f32>>
    %51 = tt.expand_dims %26, 1 : tensor<512xi1> -> tensor<512x1xi1>
    %52 = tt.broadcast %51 : tensor<512x1xi1> -> tensor<512x8xi1>
    %53 = tt.load %50 mask %52 : tensor<512x8xi1> : tensor<512x8x!tt.ptr<f32>> -> tensor<512x8xf32>
    %54 = tt.splat %arg10 : f32 -> tensor<512x8xf32>
    %55 = arith.divf %53, %54 : tensor<512x8xf32>
    %56 = arith.bitcast %55 : tensor<512x8xf32> to tensor<512x8xi32>
    %57 = tt.splat %c-2147483648_i32 : i32 -> tensor<512x8xi32>
    %58 = arith.andi %56, %57 : tensor<512x8xi32>
    %59 = arith.xori %56, %58 : tensor<512x8xi32>
    %60 = tt.splat %c1139802112_i32 : i32 -> tensor<512x8xi32>
    %61 = arith.cmpi sge, %59, %60 : tensor<512x8xi32>
    %62 = tt.splat %c127_i8 : i8 -> tensor<512x8xi8>
    %63 = tt.splat %c1015021568_i32 : i32 -> tensor<512x8xi32>
    %64 = arith.cmpi slt, %59, %63 : tensor<512x8xi32>
    %65 = arith.bitcast %59 : tensor<512x8xi32> to tensor<512x8xf32>
    %66 = tt.splat %cst : f32 -> tensor<512x8xf32>
    %67 = arith.addf %65, %66 : tensor<512x8xf32>
    %68 = arith.bitcast %67 : tensor<512x8xf32> to tensor<512x8xi32>
    %69 = tt.splat %c-1182793728_i32 : i32 -> tensor<512x8xi32>
    %70 = arith.addi %68, %69 : tensor<512x8xi32>
    %71 = arith.trunci %70 : tensor<512x8xi32> to tensor<512x8xi8>
    %72 = tt.splat %c-1006108673_i32 : i32 -> tensor<512x8xi32>
    %73 = arith.addi %59, %72 : tensor<512x8xi32>
    %74 = tt.splat %c20_i32 : i32 -> tensor<512x8xi32>
    %75 = arith.shrsi %59, %74 : tensor<512x8xi32>
    %76 = tt.splat %c1_i32 : i32 -> tensor<512x8xi32>
    %77 = arith.andi %75, %76 : tensor<512x8xi32>
    %78 = arith.trunci %77 : tensor<512x8xi32> to tensor<512x8xi8>
    %79 = arith.extsi %78 : tensor<512x8xi8> to tensor<512x8xi32>
    %80 = arith.addi %73, %79 : tensor<512x8xi32>
    %81 = arith.shrsi %80, %74 : tensor<512x8xi32>
    %82 = arith.trunci %81 : tensor<512x8xi32> to tensor<512x8xi8>
    %83 = arith.select %64, %71, %82 : tensor<512x8xi1>, tensor<512x8xi8>
    %84 = arith.select %61, %62, %83 : tensor<512x8xi1>, tensor<512x8xi8>
    %85 = tt.splat %c24_i32 : i32 -> tensor<512x8xi32>
    %86 = arith.shrui %58, %85 : tensor<512x8xi32>
    %87 = arith.trunci %86 : tensor<512x8xi32> to tensor<512x8xi8>
    %88 = arith.ori %84, %87 : tensor<512x8xi8>
    tt.store %40, %88 mask %52 : tensor<512x8xi1> : tensor<512x8x!tt.ptr<i8>>, tensor<512x8xi8>
    %89 = tt.splat %11 : index -> tensor<512xindex>
    %90 = arith.addi %89, %18 : tensor<512xindex>
    %91 = arith.addi %90, %22 : tensor<512xindex>
    %92 = tt.splat %9 : index -> tensor<512xindex>
    %93 = arith.addi %91, %92 : tensor<512xindex>
    %94 = tt.splat %c32 : index -> tensor<512x8xindex>
    %95 = arith.muli %29, %94 : tensor<512x8xindex>
    %96 = tt.expand_dims %93, 1 : tensor<512xindex> -> tensor<512x1xindex>
    %97 = tt.broadcast %96 : tensor<512x1xindex> -> tensor<512x8xindex>
    %98 = arith.addi %95, %97 : tensor<512x8xindex>
    %99 = tt.addptr %arg3, %98 : !tt.ptr<i8>, tensor<512x8xindex> -> tensor<512x8x!tt.ptr<i8>>
    %100 = arith.addi %44, %29 : tensor<512x8xindex>
    %101 = arith.addi %100, %47 : tensor<512x8xindex>
    %102 = tt.addptr %arg1, %101 : !tt.ptr<f32>, tensor<512x8xindex> -> tensor<512x8x!tt.ptr<f32>>
    %103 = tt.load %102 mask %52 : tensor<512x8xi1> : tensor<512x8x!tt.ptr<f32>> -> tensor<512x8xf32>
    %104 = tt.splat %arg11 : f32 -> tensor<512x8xf32>
    %105 = arith.divf %103, %104 : tensor<512x8xf32>
    %106 = arith.bitcast %105 : tensor<512x8xf32> to tensor<512x8xi32>
    %107 = arith.andi %106, %57 : tensor<512x8xi32>
    %108 = arith.xori %106, %107 : tensor<512x8xi32>
    %109 = arith.cmpi sge, %108, %60 : tensor<512x8xi32>
    %110 = arith.cmpi slt, %108, %63 : tensor<512x8xi32>
    %111 = arith.bitcast %108 : tensor<512x8xi32> to tensor<512x8xf32>
    %112 = arith.addf %111, %66 : tensor<512x8xf32>
    %113 = arith.bitcast %112 : tensor<512x8xf32> to tensor<512x8xi32>
    %114 = arith.addi %113, %69 : tensor<512x8xi32>
    %115 = arith.trunci %114 : tensor<512x8xi32> to tensor<512x8xi8>
    %116 = arith.addi %108, %72 : tensor<512x8xi32>
    %117 = arith.shrsi %108, %74 : tensor<512x8xi32>
    %118 = arith.andi %117, %76 : tensor<512x8xi32>
    %119 = arith.trunci %118 : tensor<512x8xi32> to tensor<512x8xi8>
    %120 = arith.extsi %119 : tensor<512x8xi8> to tensor<512x8xi32>
    %121 = arith.addi %116, %120 : tensor<512x8xi32>
    %122 = arith.shrsi %121, %74 : tensor<512x8xi32>
    %123 = arith.trunci %122 : tensor<512x8xi32> to tensor<512x8xi8>
    %124 = arith.select %110, %115, %123 : tensor<512x8xi1>, tensor<512x8xi8>
    %125 = arith.select %109, %62, %124 : tensor<512x8xi1>, tensor<512x8xi8>
    %126 = arith.shrui %107, %85 : tensor<512x8xi32>
    %127 = arith.trunci %126 : tensor<512x8xi32> to tensor<512x8xi8>
    %128 = arith.ori %125, %127 : tensor<512x8xi8>
    tt.store %99, %128 mask %52 : tensor<512x8xi1> : tensor<512x8x!tt.ptr<i8>>, tensor<512x8xi8>
    return
  }
}
