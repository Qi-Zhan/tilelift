module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_attention_merge_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c4_i32 = arith.constant 4 : i32
    %c127_i32 = arith.constant 127 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.divsi %arg8, %c4_i32 : i32
    %1 = arith.muli %arg6, %arg7 : i32
    %2 = arith.muli %1, %0 : i32
    %3 = arith.addi %2, %c127_i32 : i32
    %4 = arith.divsi %3, %c128_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    affine.parallel (%arg9) = (0) to (symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %9 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %10 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      %11 = tt.make_ptr {tile.source_arg = 5 : i32} : <f32>
      func.call @launch_hecbench_master_attention_merge_f32_block(%6, %7, %8, %9, %10, %11, %arg6, %arg7, %arg8) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_attention_merge_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<f32>, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 128>, tile.block_threads = 128 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_attention_merge_f32} {
    %cst = arith.constant 0xFF800000 : f32
    %c128 = arith.constant 128 : index
    %c128_i32 = arith.constant 128 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %cst_0 = arith.constant 0x7F800000 : f32
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.divsi %arg8, %c4_i32 : i32
    %3 = arith.muli %arg6, %arg7 : i32
    %4 = arith.muli %3, %2 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg7 : i32 to index
    %7 = arith.muli %0, %c128_i32 : i32
    %8 = tt.make_range 0 to 128 : tensor<128xindex>
    %9 = arith.index_cast %8 : tensor<128xindex> to tensor<128xi32>
    %10 = tt.splat %7 : i32 -> tensor<128xi32>
    %11 = arith.addi %10, %9 : tensor<128xi32>
    %12 = tt.splat %2 : i32 -> tensor<128xi32>
    %13 = arith.remsi %11, %12 : tensor<128xi32>
    %14 = arith.index_cast %13 : tensor<128xi32> to tensor<128xindex>
    %15 = arith.divsi %11, %12 : tensor<128xi32>
    %16 = tt.splat %arg7 : i32 -> tensor<128xi32>
    %17 = arith.remsi %15, %16 : tensor<128xi32>
    %18 = tt.splat %arg8 : i32 -> tensor<128xi32>
    %19 = arith.muli %17, %18 : tensor<128xi32>
    %20 = arith.index_cast %19 : tensor<128xi32> to tensor<128xindex>
    %21 = arith.index_cast %15 : tensor<128xi32> to tensor<128xindex>
    %22 = tt.splat %6 : index -> tensor<128xindex>
    %23 = arith.remsi %21, %22 : tensor<128xindex>
    %24 = arith.addi %23, %22 : tensor<128xindex>
    %25 = tt.splat %c0 : index -> tensor<128xindex>
    %26 = arith.cmpi slt, %23, %25 : tensor<128xindex>
    %27 = arith.select %26, %24, %23 : tensor<128xi1>, tensor<128xindex>
    %28 = arith.divsi %15, %16 : tensor<128xi32>
    %29 = arith.muli %28, %16 : tensor<128xi32>
    %30 = arith.muli %29, %18 : tensor<128xi32>
    %31 = arith.index_cast %30 : tensor<128xi32> to tensor<128xindex>
    %32 = arith.index_cast %29 : tensor<128xi32> to tensor<128xindex>
    %33 = arith.muli %1, %c128 : index
    %34 = tt.splat %33 : index -> tensor<128xindex>
    %35 = arith.addi %8, %34 : tensor<128xindex>
    %36 = tt.splat %5 : index -> tensor<128xindex>
    %37 = arith.cmpi slt, %35, %36 : tensor<128xindex>
    %38 = tt.splat %c0_i32 : i32 -> tensor<128xi32>
    %39 = arith.cmpi eq, %13, %38 : tensor<128xi32>
    %40 = tt.splat %c4_i32 : i32 -> tensor<128xi32>
    %41 = arith.muli %13, %40 : tensor<128xi32>
    %42 = arith.addi %32, %27 : tensor<128xindex>
    %43 = tt.addptr %arg4, %42 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %44 = tt.load %43 mask %37 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %45 = tt.addptr %arg5, %42 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %46 = tt.load %45 mask %37 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %47 = math.absf %44 : tensor<128xf32>
    %48 = tt.splat %cst_0 : f32 -> tensor<128xf32>
    %49 = arith.cmpf oeq, %47, %48 : tensor<128xf32>
    %50 = tt.splat %cst : f32 -> tensor<128xf32>
    %51 = arith.select %49, %50, %44 : tensor<128xi1>, tensor<128xf32>
    %52 = math.absf %46 : tensor<128xf32>
    %53 = arith.cmpf oeq, %52, %48 : tensor<128xf32>
    %54 = arith.select %53, %50, %46 : tensor<128xi1>, tensor<128xf32>
    %55 = arith.maximumf %51, %54 : tensor<128xf32>
    %56 = arith.subf %51, %55 : tensor<128xf32>
    %57 = arith.subf %54, %55 : tensor<128xf32>
    %58 = math.exp %56 : tensor<128xf32>
    %59 = math.exp %57 : tensor<128xf32>
    %60 = arith.addf %58, %59 : tensor<128xf32>
    %61 = arith.divf %58, %60 : tensor<128xf32>
    %62 = arith.divf %59, %60 : tensor<128xf32>
    %63 = arith.cmpi slt, %41, %18 : tensor<128xi32>
    %64 = arith.andi %37, %63 : tensor<128xi1>
    %65 = tt.splat %c4 : index -> tensor<128xindex>
    %66 = arith.muli %14, %65 : tensor<128xindex>
    %67 = tt.make_range 0 to 4 : tensor<4xindex>
    %68 = tt.expand_dims %67, 0 : tensor<4xindex> -> tensor<1x4xindex>
    %69 = tt.broadcast %68 : tensor<1x4xindex> -> tensor<128x4xindex>
    %70 = tt.expand_dims %66, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %71 = tt.broadcast %70 : tensor<128x1xindex> -> tensor<128x4xindex>
    %72 = arith.addi %69, %71 : tensor<128x4xindex>
    %73 = tt.expand_dims %31, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %74 = tt.broadcast %73 : tensor<128x1xindex> -> tensor<128x4xindex>
    %75 = arith.addi %72, %74 : tensor<128x4xindex>
    %76 = tt.expand_dims %20, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %77 = tt.broadcast %76 : tensor<128x1xindex> -> tensor<128x4xindex>
    %78 = arith.addi %75, %77 : tensor<128x4xindex>
    %79 = tt.addptr %arg0, %78 : !tt.ptr<f32>, tensor<128x4xindex> -> tensor<128x4x!tt.ptr<f32>>
    %80 = tt.addptr %arg1, %78 : !tt.ptr<f32>, tensor<128x4xindex> -> tensor<128x4x!tt.ptr<f32>>
    %81 = tt.expand_dims %64, 1 : tensor<128xi1> -> tensor<128x1xi1>
    %82 = tt.broadcast %81 : tensor<128x1xi1> -> tensor<128x4xi1>
    %83 = tt.load %80 mask %82 : tensor<128x4xi1> : tensor<128x4x!tt.ptr<f32>> -> tensor<128x4xf32>
    %84 = tt.expand_dims %61, 1 : tensor<128xf32> -> tensor<128x1xf32>
    %85 = tt.broadcast %84 : tensor<128x1xf32> -> tensor<128x4xf32>
    %86 = arith.mulf %83, %85 : tensor<128x4xf32>
    %87 = tt.addptr %arg2, %78 : !tt.ptr<f32>, tensor<128x4xindex> -> tensor<128x4x!tt.ptr<f32>>
    %88 = tt.load %87 mask %82 : tensor<128x4xi1> : tensor<128x4x!tt.ptr<f32>> -> tensor<128x4xf32>
    %89 = tt.expand_dims %62, 1 : tensor<128xf32> -> tensor<128x1xf32>
    %90 = tt.broadcast %89 : tensor<128x1xf32> -> tensor<128x4xf32>
    %91 = arith.mulf %88, %90 : tensor<128x4xf32>
    %92 = arith.addf %86, %91 : tensor<128x4xf32>
    tt.store %79, %92 mask %82 : tensor<128x4xi1> : tensor<128x4x!tt.ptr<f32>>, tensor<128x4xf32>
    %93 = arith.andi %37, %39 : tensor<128xi1>
    %94 = math.log %60 : tensor<128xf32>
    %95 = arith.addf %94, %55 : tensor<128xf32>
    %96 = tt.addptr %arg3, %42 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %96, %95 mask %93 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    return
  }
}
