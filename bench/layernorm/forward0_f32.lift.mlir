#map = affine_map<()[s0] -> ((s0 + 1023) floordiv 1024)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_layernorm_forward0_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %arg6: i32, %arg7: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg6 : i32 to index
    affine.parallel (%arg8) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %5 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 5 : i32} : <f32>
      func.call @launch_hecbench_master_layernorm_forward0_f32_block(%1, %2, %3, %4, %5, %6, %arg6, %arg7) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_layernorm_forward0_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<f32>, %arg6: i32, %arg7: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_layernorm_forward0_f32} {
    %cst = arith.constant 1.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c4_i64 = arith.constant 4 : i64
    %c1023 = arith.constant 1023 : index
    %c-4 = arith.constant -4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %true = arith.constant true
    %c4 = arith.constant 4 : index
    %c128_i32 = arith.constant 128 : i32
    %cst_0 = arith.constant 9.99999974E-6 : f32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c4_i32 = arith.constant 4 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1024 = arith.constant 1024 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg7 : i32 to index
    %3 = arith.sitofp %arg7 : i32 to f32
    %4 = arith.muli %0, %arg7 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 256>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %7 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 3 : i64} : <f32>
    %8 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %9 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 5 : i64} : <f32>
    %10 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 6 : i64} : <f32>
    %11 = tt.make_range 0 to 256 : tensor<256xindex>
    %12 = arith.index_cast %11 : tensor<256xindex> to tensor<256xi32>
    %13 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %14 = arith.divui %12, %13 : tensor<256xi32>
    %15 = arith.remui %12, %13 : tensor<256xi32>
    %16 = tt.splat %c128_i32 : i32 -> tensor<256xi32>
    %17 = arith.muli %14, %16 : tensor<256xi32>
    %18 = tt.splat %c4_i32 : i32 -> tensor<256xi32>
    %19 = arith.muli %15, %18 : tensor<256xi32>
    %20 = arith.addi %17, %19 : tensor<256xi32>
    %21 = tt.addptr %6, %11 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %22 = tt.splat %cst_1 : f32 -> tensor<256xf32>
    tt.store %21, %22 : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %23 = arith.index_cast %20 : tensor<256xi32> to tensor<256xindex>
    %24 = tt.splat %c4 : index -> tensor<256xindex>
    %25 = arith.muli %11, %24 : tensor<256xindex>
    %26 = tt.addptr %7, %25 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %27 = tt.addptr %26, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %28 = tt.addptr %26, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %29 = tt.addptr %26, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg8 = 0 to #map()[%2] {
      %65 = tt.splat %c-4 : index -> tensor<256xindex>
      %66 = arith.muli %11, %65 : tensor<256xindex>
      %67 = tt.splat %2 : index -> tensor<256xindex>
      %68 = arith.addi %66, %67 : tensor<256xindex>
      %69 = tt.splat %c1023 : index -> tensor<256xindex>
      %70 = arith.addi %68, %69 : tensor<256xindex>
      %71 = tt.splat %c1024 : index -> tensor<256xindex>
      %72 = arith.divsi %70, %71 : tensor<256xindex>
      %73 = tt.splat %arg8 : index -> tensor<256xindex>
      %74 = arith.cmpi slt, %73, %72 : tensor<256xindex>
      %75 = arith.muli %arg8, %c1024 : index
      %76 = tt.splat %75 : index -> tensor<256xindex>
      %77 = arith.addi %23, %76 : tensor<256xindex>
      %78 = tt.splat %5 : index -> tensor<256xindex>
      %79 = arith.addi %77, %78 : tensor<256xindex>
      %80 = arith.muli %79, %24 : tensor<256xindex>
      %81 = arith.index_cast %80 : tensor<256xindex> to tensor<256xi64>
      %82 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %83 = arith.divsi %81, %82 : tensor<256xi64>
      %84 = tt.addptr %arg3, %83 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %85 = tt.load %84 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %26, %85 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %86 = tt.addptr %84, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %87 = tt.load %86 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %27, %87 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %88 = tt.addptr %84, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %89 = tt.load %88 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %28, %89 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %90 = tt.addptr %84, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %91 = tt.load %90 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %29, %91 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      affine.for %arg9 = 0 to 4 {
        %92 = tt.splat %arg9 : index -> tensor<256xindex>
        %93 = arith.addi %25, %92 : tensor<256xindex>
        %94 = tt.addptr %7, %93 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %95 = tt.load %94 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %96 = tt.load %21 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %97 = arith.addf %96, %95 : tensor<256xf32>
        tt.store %21, %97 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %30 = tt.load %21 : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %31 = arith.addf %30, %22 : tensor<256xf32>
    %32 = tt.splat %c0 : index -> tensor<256xindex>
    %33 = tt.reduce %31 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg8: f32, %arg9: f32):
      %65 = arith.addf %arg9, %arg8 : f32
      tt.reduce.return %65 : f32
    } : (tensor<256xf32>) -> f32
    %34 = arith.divf %33, %3 : f32
    %35 = arith.cmpi eq, %32, %11 : tensor<256xindex>
    %36 = tt.addptr %arg1, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %37 = tt.splat %36 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %38 = tt.splat %34 : f32 -> tensor<256xf32>
    tt.store %37, %38 mask %35 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    tt.store %21, %22 : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    affine.for %arg8 = 0 to #map()[%2] {
      %65 = tt.splat %c-4 : index -> tensor<256xindex>
      %66 = arith.muli %11, %65 : tensor<256xindex>
      %67 = tt.splat %2 : index -> tensor<256xindex>
      %68 = arith.addi %66, %67 : tensor<256xindex>
      %69 = tt.splat %c1023 : index -> tensor<256xindex>
      %70 = arith.addi %68, %69 : tensor<256xindex>
      %71 = tt.splat %c1024 : index -> tensor<256xindex>
      %72 = arith.divsi %70, %71 : tensor<256xindex>
      %73 = tt.splat %arg8 : index -> tensor<256xindex>
      %74 = arith.cmpi slt, %73, %72 : tensor<256xindex>
      %75 = arith.muli %arg8, %c1024 : index
      %76 = tt.splat %75 : index -> tensor<256xindex>
      %77 = arith.addi %23, %76 : tensor<256xindex>
      %78 = tt.splat %5 : index -> tensor<256xindex>
      %79 = arith.addi %77, %78 : tensor<256xindex>
      %80 = arith.muli %79, %24 : tensor<256xindex>
      %81 = arith.index_cast %80 : tensor<256xindex> to tensor<256xi64>
      %82 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %83 = arith.divsi %81, %82 : tensor<256xi64>
      %84 = tt.addptr %arg3, %83 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %85 = tt.load %84 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %26, %85 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %86 = tt.addptr %84, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %87 = tt.load %86 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %27, %87 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %88 = tt.addptr %84, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %89 = tt.load %88 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %28, %89 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %90 = tt.addptr %84, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %91 = tt.load %90 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %29, %91 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      affine.for %arg9 = 0 to 4 {
        %92 = tt.splat %arg9 : index -> tensor<256xindex>
        %93 = arith.addi %25, %92 : tensor<256xindex>
        %94 = tt.addptr %7, %93 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %95 = tt.load %94 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %96 = arith.subf %95, %38 : tensor<256xf32>
        %97 = arith.mulf %96, %96 : tensor<256xf32>
        %98 = tt.load %21 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %99 = arith.addf %98, %97 : tensor<256xf32>
        tt.store %21, %99 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %39 = tt.load %21 : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %40 = arith.addf %39, %22 : tensor<256xf32>
    %41 = tt.reduce %40 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg8: f32, %arg9: f32):
      %65 = arith.addf %arg9, %arg8 : f32
      tt.reduce.return %65 : f32
    } : (tensor<256xf32>) -> f32
    %42 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
    %43 = arith.cmpi eq, %12, %42 : tensor<256xi32>
    %44 = arith.divf %41, %3 : f32
    %45 = arith.addf %44, %cst_0 : f32
    %46 = math.sqrt %45 : f32
    %47 = arith.divf %cst, %46 : f32
    %48 = tt.splat %true : i1 -> tensor<256xi1>
    %49 = arith.andi %43, %48 : tensor<256xi1>
    %50 = tt.addptr %arg2, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %51 = tt.splat %50 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %52 = tt.splat %47 : f32 -> tensor<256xf32>
    tt.store %51, %52 mask %49 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %53 = tt.addptr %9, %25 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %54 = tt.addptr %53, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %55 = tt.addptr %53, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %56 = tt.addptr %53, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %57 = tt.addptr %10, %25 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %58 = tt.addptr %57, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %59 = tt.addptr %57, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %60 = tt.addptr %57, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %61 = tt.addptr %8, %25 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %62 = tt.addptr %61, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %63 = tt.addptr %61, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %64 = tt.addptr %61, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg8 = 0 to #map()[%2] {
      %65 = tt.splat %c-4 : index -> tensor<256xindex>
      %66 = arith.muli %11, %65 : tensor<256xindex>
      %67 = tt.splat %2 : index -> tensor<256xindex>
      %68 = arith.addi %66, %67 : tensor<256xindex>
      %69 = tt.splat %c1023 : index -> tensor<256xindex>
      %70 = arith.addi %68, %69 : tensor<256xindex>
      %71 = tt.splat %c1024 : index -> tensor<256xindex>
      %72 = arith.divsi %70, %71 : tensor<256xindex>
      %73 = tt.splat %arg8 : index -> tensor<256xindex>
      %74 = arith.cmpi slt, %73, %72 : tensor<256xindex>
      %75 = arith.muli %arg8, %c1024 : index
      %76 = tt.splat %75 : index -> tensor<256xindex>
      %77 = arith.addi %23, %76 : tensor<256xindex>
      %78 = tt.splat %5 : index -> tensor<256xindex>
      %79 = arith.addi %77, %78 : tensor<256xindex>
      %80 = arith.muli %79, %24 : tensor<256xindex>
      %81 = arith.index_cast %80 : tensor<256xindex> to tensor<256xi64>
      %82 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %83 = arith.divsi %81, %82 : tensor<256xi64>
      %84 = tt.addptr %arg3, %83 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %85 = tt.load %84 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %26, %85 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %86 = tt.addptr %84, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %87 = tt.load %86 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %27, %87 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %88 = tt.addptr %84, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %89 = tt.load %88 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %28, %89 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %90 = tt.addptr %84, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %91 = tt.load %90 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %29, %91 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %92 = arith.muli %77, %24 : tensor<256xindex>
      %93 = arith.index_cast %92 : tensor<256xindex> to tensor<256xi64>
      %94 = arith.divsi %93, %82 : tensor<256xi64>
      %95 = tt.addptr %arg4, %94 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %96 = tt.load %95 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %53, %96 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %97 = tt.addptr %95, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %98 = tt.load %97 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %54, %98 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %99 = tt.addptr %95, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %100 = tt.load %99 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %55, %100 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %101 = tt.addptr %95, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %102 = tt.load %101 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %56, %102 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %103 = tt.addptr %arg5, %94 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %104 = tt.load %103 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %57, %104 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %105 = tt.addptr %103, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %106 = tt.load %105 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %58, %106 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %107 = tt.addptr %103, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %108 = tt.load %107 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %59, %108 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %109 = tt.addptr %103, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %110 = tt.load %109 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %60, %110 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %111 = tt.expand_dims %25, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %112 = tt.broadcast %111 : tensor<256x1xindex> -> tensor<256x4xindex>
      %113 = tt.make_range 0 to 4 : tensor<4xindex>
      %114 = tt.expand_dims %113, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %115 = tt.broadcast %114 : tensor<1x4xindex> -> tensor<256x4xindex>
      %116 = arith.addi %112, %115 : tensor<256x4xindex>
      %117 = tt.addptr %8, %116 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %118 = tt.addptr %7, %116 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %119 = tt.expand_dims %74, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %120 = tt.broadcast %119 : tensor<256x1xi1> -> tensor<256x4xi1>
      %121 = tt.load %118 mask %120 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %122 = tt.expand_dims %38, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %123 = tt.broadcast %122 : tensor<256x1xf32> -> tensor<256x4xf32>
      %124 = arith.subf %121, %123 : tensor<256x4xf32>
      %125 = tt.expand_dims %52, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %126 = tt.broadcast %125 : tensor<256x1xf32> -> tensor<256x4xf32>
      %127 = arith.mulf %124, %126 : tensor<256x4xf32>
      %128 = tt.addptr %9, %116 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %129 = tt.load %128 mask %120 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %130 = arith.mulf %127, %129 : tensor<256x4xf32>
      %131 = tt.addptr %10, %116 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %132 = tt.load %131 mask %120 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %133 = arith.addf %130, %132 : tensor<256x4xf32>
      tt.store %117, %133 mask %120 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %134 = tt.addptr %arg0, %83 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %135 = tt.load %61 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %134, %135 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %136 = tt.load %62 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %137 = tt.addptr %134, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %137, %136 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %138 = tt.load %63 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %139 = tt.addptr %134, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %139, %138 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %140 = tt.load %64 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %141 = tt.addptr %134, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %141, %140 mask %74 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
