module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_store_kv_cache_256x1_u64_i32(%arg0: memref<?xi64>, %arg1: memref<?xi64>, %arg2: memref<?xi32>, %arg3: i64, %arg4: memref<?xi64>, %arg5: memref<?xi64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c8_i64 = arith.constant 8 : i64
    %c7_i64 = arith.constant 7 : i64
    %0 = arith.addi %arg3, %c7_i64 : i64
    %1 = arith.divsi %0, %c8_i64 : i64
    %2 = arith.trunci %1 : i64 to i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg9) = (0) to (symbol(%3)) {
      %4 = tt.make_ptr {tile.source_arg = 0 : i32} : <i64>
      %5 = tt.make_ptr {tile.source_arg = 1 : i32} : <i64>
      %6 = tt.make_ptr {tile.source_arg = 2 : i32} : <i32>
      %7 = tt.make_ptr {tile.source_arg = 4 : i32} : <i64>
      %8 = tt.make_ptr {tile.source_arg = 5 : i32} : <i64>
      func.call @launch_hecbench_master_store_kv_cache_256x1_u64_i32_block(%4, %5, %6, %arg3, %7, %8, %arg6, %arg7, %arg8) : (!tt.ptr<i64>, !tt.ptr<i64>, !tt.ptr<i32>, i64, !tt.ptr<i64>, !tt.ptr<i64>, i64, i64, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_store_kv_cache_256x1_u64_i32_block(%arg0: !tt.ptr<i64>, %arg1: !tt.ptr<i64>, %arg2: !tt.ptr<i32>, %arg3: i64, %arg4: !tt.ptr<i64>, %arg5: !tt.ptr<i64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_store_kv_cache_256x1_u64_i32} {
    %c8 = arith.constant 8 : index
    %c256_i32 = arith.constant 256 : i32
    %c32_i64 = arith.constant 32 : i64
    %c32_i32 = arith.constant 32 : i32
    %c32 = arith.constant 32 : index
    %c-1 = arith.constant -1 : index
    %c-32 = arith.constant -32 : index
    %c0 = arith.constant 0 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i64 to index
    %3 = arith.index_cast %arg8 : i64 to index
    %4 = arith.muli %0, %c256_i32 : i32
    %5 = tt.make_range 0 to 256 : tensor<256xindex>
    %6 = arith.index_cast %5 : tensor<256xindex> to tensor<256xi32>
    %7 = tt.splat %4 : i32 -> tensor<256xi32>
    %8 = arith.addi %7, %6 : tensor<256xi32>
    %9 = arith.index_cast %8 : tensor<256xi32> to tensor<256xindex>
    %10 = tt.splat %c-1 : index -> tensor<256xindex>
    %11 = arith.subi %10, %9 : tensor<256xindex>
    %12 = tt.splat %c0 : index -> tensor<256xindex>
    %13 = arith.cmpi slt, %9, %12 : tensor<256xindex>
    %14 = arith.select %13, %11, %9 : tensor<256xi1>, tensor<256xindex>
    %15 = tt.splat %c32 : index -> tensor<256xindex>
    %16 = arith.divsi %14, %15 : tensor<256xindex>
    %17 = arith.subi %10, %16 : tensor<256xindex>
    %18 = arith.select %13, %17, %16 : tensor<256xi1>, tensor<256xindex>
    %19 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %20 = arith.divsi %8, %19 : tensor<256xi32>
    %21 = arith.extsi %20 : tensor<256xi32> to tensor<256xi64>
    %22 = tt.splat %arg7 : i64 -> tensor<256xi64>
    %23 = arith.muli %21, %22 : tensor<256xi64>
    %24 = arith.index_cast %23 : tensor<256xi64> to tensor<256xindex>
    %25 = arith.remsi %8, %19 : tensor<256xi32>
    %26 = tt.splat %2 : index -> tensor<256xindex>
    %27 = tt.splat %1 : index -> tensor<256xindex>
    %28 = tt.mask "(d0)[s0, s1] : (-(d0 floordiv 32) + s1 * -8 + s0 - 1 >= 0)"(%5, %26, %27) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %29 = arith.divsi %5, %15 : tensor<256xindex>
    %30 = arith.muli %1, %c8 : index
    %31 = tt.splat %30 : index -> tensor<256xindex>
    %32 = arith.addi %29, %31 : tensor<256xindex>
    %33 = tt.addptr %arg2, %32 : !tt.ptr<i32>, tensor<256xindex> -> tensor<256x!tt.ptr<i32>>
    %34 = tt.load %33 mask %28 : tensor<256xi1> : tensor<256x!tt.ptr<i32>> -> tensor<256xi32>
    %35 = arith.extsi %34 : tensor<256xi32> to tensor<256xi64>
    %36 = tt.splat %arg6 : i64 -> tensor<256xi64>
    %37 = arith.muli %35, %36 : tensor<256xi64>
    %38 = arith.index_cast %37 : tensor<256xi64> to tensor<256xindex>
    %39 = arith.extsi %25 : tensor<256xi32> to tensor<256xi64>
    %40 = tt.splat %c-32 : index -> tensor<256xindex>
    %41 = arith.muli %18, %40 : tensor<256xindex>
    affine.for %arg9 = 0 to %3 {
      %42 = arith.index_cast %arg9 : index to i64
      %43 = arith.muli %42, %c32_i64 : i64
      %44 = tt.splat %43 : i64 -> tensor<256xi64>
      %45 = arith.addi %39, %44 : tensor<256xi64>
      %46 = arith.index_cast %45 : tensor<256xi64> to tensor<256xindex>
      %47 = arith.muli %arg9, %c32 : index
      %48 = tt.splat %47 : index -> tensor<256xindex>
      %49 = arith.addi %48, %9 : tensor<256xindex>
      %50 = arith.addi %49, %24 : tensor<256xindex>
      %51 = arith.addi %50, %41 : tensor<256xindex>
      %52 = tt.addptr %arg4, %51 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
      %53 = tt.load %52 mask %28 : tensor<256xi1> : tensor<256x!tt.ptr<i64>> -> tensor<256xi64>
      %54 = arith.addi %46, %38 : tensor<256xindex>
      %55 = tt.addptr %arg0, %54 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
      tt.store %55, %53 mask %28 : tensor<256xi1> : tensor<256x!tt.ptr<i64>>, tensor<256xi64>
      %56 = tt.addptr %arg5, %51 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
      %57 = tt.load %56 mask %28 : tensor<256xi1> : tensor<256x!tt.ptr<i64>> -> tensor<256xi64>
      %58 = tt.addptr %arg1, %54 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
      tt.store %58, %57 mask %28 : tensor<256xi1> : tensor<256x!tt.ptr<i64>>, tensor<256xi64>
    }
    return
  }
}
