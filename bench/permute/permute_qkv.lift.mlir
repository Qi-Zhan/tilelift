module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_permute_qkv_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.muli %arg2, %arg3 : i32
    %1 = arith.muli %0, %arg4 : i32
    %2 = arith.addi %1, %c255_i32 : i32
    %3 = arith.divsi %2, %c256_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%4)) {
      %5 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_permute_qkv_f32_block(%5, %6, %arg2, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_permute_qkv_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_permute_qkv_f32} {
    %c256 = arith.constant 256 : index
    %c256_i32 = arith.constant 256 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c3_i32 = arith.constant 3 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.divsi %arg4, %arg5 : i32
    %3 = arith.muli %arg2, %arg3 : i32
    %4 = arith.muli %3, %arg4 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.muli %arg2, %c2_i32 : i32
    %7 = arith.muli %6, %arg3 : i32
    %8 = arith.muli %7, %arg4 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = arith.index_cast %2 : i32 to index
    %11 = arith.muli %arg3, %2 : i32
    %12 = arith.index_cast %11 : i32 to index
    %13 = arith.muli %arg5, %2 : i32
    %14 = arith.index_cast %13 : i32 to index
    %15 = arith.muli %13, %arg3 : i32
    %16 = arith.muli %arg2, %13 : i32
    %17 = arith.muli %16, %arg3 : i32
    %18 = arith.index_cast %17 : i32 to index
    %19 = arith.muli %14, %c2 : index
    %20 = arith.muli %0, %c256_i32 : i32
    %21 = tt.make_range 0 to 256 : tensor<256xindex>
    %22 = arith.index_cast %21 : tensor<256xindex> to tensor<256xi32>
    %23 = tt.splat %20 : i32 -> tensor<256xi32>
    %24 = arith.addi %23, %22 : tensor<256xi32>
    %25 = tt.splat %15 : i32 -> tensor<256xi32>
    %26 = arith.divsi %24, %25 : tensor<256xi32>
    %27 = tt.splat %arg3 : i32 -> tensor<256xi32>
    %28 = arith.muli %26, %27 : tensor<256xi32>
    %29 = tt.splat %c3_i32 : i32 -> tensor<256xi32>
    %30 = arith.muli %28, %29 : tensor<256xi32>
    %31 = tt.splat %13 : i32 -> tensor<256xi32>
    %32 = arith.muli %30, %31 : tensor<256xi32>
    %33 = arith.index_cast %32 : tensor<256xi32> to tensor<256xindex>
    %34 = arith.remsi %24, %25 : tensor<256xi32>
    %35 = arith.index_cast %34 : tensor<256xi32> to tensor<256xindex>
    %36 = tt.splat %12 : index -> tensor<256xindex>
    %37 = arith.remsi %35, %36 : tensor<256xindex>
    %38 = arith.addi %37, %36 : tensor<256xindex>
    %39 = tt.splat %c0 : index -> tensor<256xindex>
    %40 = arith.cmpi slt, %37, %39 : tensor<256xindex>
    %41 = arith.select %40, %38, %37 : tensor<256xi1>, tensor<256xindex>
    %42 = tt.splat %10 : index -> tensor<256xindex>
    %43 = arith.remsi %41, %42 : tensor<256xindex>
    %44 = arith.addi %43, %42 : tensor<256xindex>
    %45 = arith.cmpi slt, %43, %39 : tensor<256xindex>
    %46 = arith.select %45, %44, %43 : tensor<256xi1>, tensor<256xindex>
    %47 = tt.splat %11 : i32 -> tensor<256xi32>
    %48 = arith.remsi %34, %47 : tensor<256xi32>
    %49 = arith.index_cast %48 : tensor<256xi32> to tensor<256xindex>
    %50 = arith.remsi %49, %42 : tensor<256xindex>
    %51 = arith.addi %50, %42 : tensor<256xindex>
    %52 = arith.cmpi slt, %50, %39 : tensor<256xindex>
    %53 = arith.select %52, %51, %50 : tensor<256xi1>, tensor<256xindex>
    %54 = tt.splat %2 : i32 -> tensor<256xi32>
    %55 = arith.divsi %48, %54 : tensor<256xi32>
    %56 = arith.muli %55, %29 : tensor<256xi32>
    %57 = arith.muli %56, %31 : tensor<256xi32>
    %58 = arith.index_cast %57 : tensor<256xi32> to tensor<256xindex>
    %59 = arith.divsi %34, %47 : tensor<256xi32>
    %60 = arith.muli %59, %54 : tensor<256xi32>
    %61 = arith.index_cast %60 : tensor<256xi32> to tensor<256xindex>
    %62 = tt.splat %18 : index -> tensor<256xindex>
    %63 = tt.splat %1 : index -> tensor<256xindex>
    %64 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%21, %62, %63) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %65 = arith.addi %33, %58 : tensor<256xindex>
    %66 = arith.addi %65, %61 : tensor<256xindex>
    %67 = arith.addi %66, %53 : tensor<256xindex>
    %68 = tt.addptr %arg1, %67 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %69 = tt.load %68 mask %64 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %70 = arith.muli %1, %c256 : index
    %71 = tt.splat %70 : index -> tensor<256xindex>
    %72 = arith.addi %21, %71 : tensor<256xindex>
    %73 = tt.addptr %arg0, %72 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    tt.store %73, %69 mask %64 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %74 = tt.splat %14 : index -> tensor<256xindex>
    %75 = arith.addi %67, %74 : tensor<256xindex>
    %76 = tt.addptr %arg1, %75 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %77 = tt.load %76 mask %64 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %78 = tt.splat %5 : index -> tensor<256xindex>
    %79 = arith.addi %21, %78 : tensor<256xindex>
    %80 = arith.addi %79, %71 : tensor<256xindex>
    %81 = tt.addptr %arg0, %80 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    tt.store %81, %77 mask %64 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %82 = tt.splat %19 : index -> tensor<256xindex>
    %83 = arith.addi %66, %82 : tensor<256xindex>
    %84 = arith.addi %83, %46 : tensor<256xindex>
    %85 = tt.addptr %arg1, %84 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %86 = tt.load %85 mask %64 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %87 = tt.splat %9 : index -> tensor<256xindex>
    %88 = arith.addi %21, %87 : tensor<256xindex>
    %89 = arith.addi %88, %71 : tensor<256xindex>
    %90 = tt.addptr %arg0, %89 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    tt.store %90, %86 mask %64 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
