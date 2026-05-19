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
    %c-1024 = arith.constant -1024 : index
    %c256 = arith.constant 256 : index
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
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %7 = tt.make_range 0 to 256 : tensor<256xindex>
    %8 = arith.index_cast %7 : tensor<256xindex> to tensor<256xi32>
    %9 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %10 = arith.divui %8, %9 : tensor<256xi32>
    %11 = arith.remui %8, %9 : tensor<256xi32>
    %12 = tt.splat %c128_i32 : i32 -> tensor<256xi32>
    %13 = arith.muli %10, %12 : tensor<256xi32>
    %14 = tt.splat %c4_i32 : i32 -> tensor<256xi32>
    %15 = arith.muli %11, %14 : tensor<256xi32>
    %16 = arith.addi %13, %15 : tensor<256xi32>
    %17 = tt.splat %cst_1 : f32 -> tensor<256xf32>
    %18 = arith.index_cast %16 : tensor<256xi32> to tensor<256xindex>
    %19 = tt.splat %c4 : index -> tensor<256xindex>
    %20 = arith.muli %7, %19 : tensor<256xindex>
    %21 = affine.for %arg8 = 0 to #map()[%2] iter_args(%arg9 = %17) -> (tensor<256xf32>) {
      %48 = tt.splat %c-4 : index -> tensor<256xindex>
      %49 = arith.muli %7, %48 : tensor<256xindex>
      %50 = tt.splat %2 : index -> tensor<256xindex>
      %51 = arith.addi %49, %50 : tensor<256xindex>
      %52 = tt.splat %c1023 : index -> tensor<256xindex>
      %53 = arith.addi %51, %52 : tensor<256xindex>
      %54 = tt.splat %c1024 : index -> tensor<256xindex>
      %55 = arith.divsi %53, %54 : tensor<256xindex>
      %56 = tt.splat %arg8 : index -> tensor<256xindex>
      %57 = arith.cmpi slt, %56, %55 : tensor<256xindex>
      %58 = affine.for %arg10 = 0 to 4 iter_args(%arg11 = %arg9) -> (tensor<256xf32>) {
        %59 = tt.splat %arg10 : index -> tensor<256xindex>
        %60 = arith.addi %20, %59 : tensor<256xindex>
        %61 = arith.muli %56, %54 : tensor<256xindex>
        %62 = arith.addi %60, %61 : tensor<256xindex>
        %63 = tt.splat %1 : index -> tensor<256xindex>
        %64 = arith.muli %63, %50 : tensor<256xindex>
        %65 = arith.addi %62, %64 : tensor<256xindex>
        %66 = arith.floordivsi %59, %19 : tensor<256xindex>
        %67 = arith.addi %7, %66 : tensor<256xindex>
        %68 = tt.splat %c256 : index -> tensor<256xindex>
        %69 = arith.floordivsi %67, %68 : tensor<256xindex>
        %70 = tt.splat %c-1024 : index -> tensor<256xindex>
        %71 = arith.muli %69, %70 : tensor<256xindex>
        %72 = arith.addi %65, %71 : tensor<256xindex>
        %73 = tt.addptr %arg3, %72 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %74 = tt.load %73 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %75 = arith.addf %arg11, %74 : tensor<256xf32>
        %76 = arith.select %57, %75, %arg11 : tensor<256xi1>, tensor<256xf32>
        affine.yield %76 : tensor<256xf32>
      }
      affine.yield %58 : tensor<256xf32>
    }
    %22 = arith.addf %21, %17 : tensor<256xf32>
    %23 = tt.splat %c0 : index -> tensor<256xindex>
    %24 = tt.reduce %22 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg8: f32, %arg9: f32):
      %48 = arith.addf %arg9, %arg8 : f32
      tt.reduce.return %48 : f32
    } : (tensor<256xf32>) -> f32
    %25 = arith.divf %24, %3 : f32
    %26 = arith.cmpi eq, %23, %7 : tensor<256xindex>
    %27 = tt.addptr %arg1, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %28 = tt.splat %27 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %29 = tt.splat %25 : f32 -> tensor<256xf32>
    tt.store %28, %29 mask %26 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %30 = affine.for %arg8 = 0 to #map()[%2] iter_args(%arg9 = %17) -> (tensor<256xf32>) {
      %48 = tt.splat %c-4 : index -> tensor<256xindex>
      %49 = arith.muli %7, %48 : tensor<256xindex>
      %50 = tt.splat %2 : index -> tensor<256xindex>
      %51 = arith.addi %49, %50 : tensor<256xindex>
      %52 = tt.splat %c1023 : index -> tensor<256xindex>
      %53 = arith.addi %51, %52 : tensor<256xindex>
      %54 = tt.splat %c1024 : index -> tensor<256xindex>
      %55 = arith.divsi %53, %54 : tensor<256xindex>
      %56 = tt.splat %arg8 : index -> tensor<256xindex>
      %57 = arith.cmpi slt, %56, %55 : tensor<256xindex>
      %58 = affine.for %arg10 = 0 to 4 iter_args(%arg11 = %arg9) -> (tensor<256xf32>) {
        %59 = tt.splat %arg10 : index -> tensor<256xindex>
        %60 = arith.addi %20, %59 : tensor<256xindex>
        %61 = arith.muli %56, %54 : tensor<256xindex>
        %62 = arith.addi %60, %61 : tensor<256xindex>
        %63 = tt.splat %1 : index -> tensor<256xindex>
        %64 = arith.muli %63, %50 : tensor<256xindex>
        %65 = arith.addi %62, %64 : tensor<256xindex>
        %66 = arith.floordivsi %59, %19 : tensor<256xindex>
        %67 = arith.addi %7, %66 : tensor<256xindex>
        %68 = tt.splat %c256 : index -> tensor<256xindex>
        %69 = arith.floordivsi %67, %68 : tensor<256xindex>
        %70 = tt.splat %c-1024 : index -> tensor<256xindex>
        %71 = arith.muli %69, %70 : tensor<256xindex>
        %72 = arith.addi %65, %71 : tensor<256xindex>
        %73 = tt.addptr %arg3, %72 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %74 = tt.load %73 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %75 = arith.subf %74, %29 : tensor<256xf32>
        %76 = arith.mulf %75, %75 : tensor<256xf32>
        %77 = arith.addf %arg11, %76 : tensor<256xf32>
        %78 = arith.select %57, %77, %arg11 : tensor<256xi1>, tensor<256xf32>
        affine.yield %78 : tensor<256xf32>
      }
      affine.yield %58 : tensor<256xf32>
    }
    %31 = arith.addf %30, %17 : tensor<256xf32>
    %32 = tt.reduce %31 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg8: f32, %arg9: f32):
      %48 = arith.addf %arg9, %arg8 : f32
      tt.reduce.return %48 : f32
    } : (tensor<256xf32>) -> f32
    %33 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
    %34 = arith.cmpi eq, %8, %33 : tensor<256xi32>
    %35 = arith.divf %32, %3 : f32
    %36 = arith.addf %35, %cst_0 : f32
    %37 = math.sqrt %36 : f32
    %38 = arith.divf %cst, %37 : f32
    %39 = tt.splat %true : i1 -> tensor<256xi1>
    %40 = arith.andi %34, %39 : tensor<256xi1>
    %41 = tt.addptr %arg2, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %42 = tt.splat %41 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %43 = tt.splat %38 : f32 -> tensor<256xf32>
    tt.store %42, %43 mask %40 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %44 = tt.addptr %6, %20 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %45 = tt.addptr %44, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %46 = tt.addptr %44, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %47 = tt.addptr %44, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg8 = 0 to #map()[%2] {
      %48 = tt.splat %c-4 : index -> tensor<256xindex>
      %49 = arith.muli %7, %48 : tensor<256xindex>
      %50 = tt.splat %2 : index -> tensor<256xindex>
      %51 = arith.addi %49, %50 : tensor<256xindex>
      %52 = tt.splat %c1023 : index -> tensor<256xindex>
      %53 = arith.addi %51, %52 : tensor<256xindex>
      %54 = tt.splat %c1024 : index -> tensor<256xindex>
      %55 = arith.divsi %53, %54 : tensor<256xindex>
      %56 = tt.splat %arg8 : index -> tensor<256xindex>
      %57 = arith.cmpi slt, %56, %55 : tensor<256xindex>
      %58 = arith.muli %arg8, %c1024 : index
      %59 = tt.splat %58 : index -> tensor<256xindex>
      %60 = arith.addi %18, %59 : tensor<256xindex>
      %61 = tt.splat %5 : index -> tensor<256xindex>
      %62 = arith.addi %60, %61 : tensor<256xindex>
      %63 = arith.muli %62, %19 : tensor<256xindex>
      %64 = arith.index_cast %63 : tensor<256xindex> to tensor<256xi64>
      %65 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %66 = arith.divsi %64, %65 : tensor<256xi64>
      %67 = tt.expand_dims %20, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %68 = tt.broadcast %67 : tensor<256x1xindex> -> tensor<256x4xindex>
      %69 = tt.make_range 0 to 4 : tensor<4xindex>
      %70 = tt.expand_dims %69, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %71 = tt.broadcast %70 : tensor<1x4xindex> -> tensor<256x4xindex>
      %72 = arith.addi %68, %71 : tensor<256x4xindex>
      %73 = tt.addptr %6, %72 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %74 = tt.expand_dims %56, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %75 = tt.broadcast %74 : tensor<256x1xindex> -> tensor<256x4xindex>
      %76 = tt.expand_dims %54, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %77 = tt.broadcast %76 : tensor<256x1xindex> -> tensor<256x4xindex>
      %78 = arith.muli %75, %77 : tensor<256x4xindex>
      %79 = arith.addi %72, %78 : tensor<256x4xindex>
      %80 = tt.splat %1 : index -> tensor<256x4xindex>
      %81 = tt.expand_dims %50, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %82 = tt.broadcast %81 : tensor<256x1xindex> -> tensor<256x4xindex>
      %83 = arith.muli %80, %82 : tensor<256x4xindex>
      %84 = arith.addi %79, %83 : tensor<256x4xindex>
      %85 = tt.expand_dims %7, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %86 = tt.broadcast %85 : tensor<256x1xindex> -> tensor<256x4xindex>
      %87 = tt.expand_dims %19, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %88 = tt.broadcast %87 : tensor<256x1xindex> -> tensor<256x4xindex>
      %89 = arith.floordivsi %71, %88 : tensor<256x4xindex>
      %90 = arith.addi %86, %89 : tensor<256x4xindex>
      %91 = tt.splat %c256 : index -> tensor<256x4xindex>
      %92 = arith.floordivsi %90, %91 : tensor<256x4xindex>
      %93 = tt.splat %c-1024 : index -> tensor<256x4xindex>
      %94 = arith.muli %92, %93 : tensor<256x4xindex>
      %95 = arith.addi %84, %94 : tensor<256x4xindex>
      %96 = tt.addptr %arg3, %95 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %97 = tt.expand_dims %57, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %98 = tt.broadcast %97 : tensor<256x1xi1> -> tensor<256x4xi1>
      %99 = tt.load %96 mask %98 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %100 = tt.expand_dims %29, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %101 = tt.broadcast %100 : tensor<256x1xf32> -> tensor<256x4xf32>
      %102 = arith.subf %99, %101 : tensor<256x4xf32>
      %103 = tt.expand_dims %43, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %104 = tt.broadcast %103 : tensor<256x1xf32> -> tensor<256x4xf32>
      %105 = arith.mulf %102, %104 : tensor<256x4xf32>
      %106 = arith.addi %79, %94 : tensor<256x4xindex>
      %107 = tt.addptr %arg4, %106 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %108 = tt.load %107 mask %98 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %109 = arith.mulf %105, %108 : tensor<256x4xf32>
      %110 = tt.addptr %arg5, %106 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %111 = tt.load %110 mask %98 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %112 = arith.addf %109, %111 : tensor<256x4xf32>
      tt.store %73, %112 mask %98 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %113 = tt.addptr %arg0, %66 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %114 = tt.load %44 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %113, %114 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %115 = tt.load %45 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %116 = tt.addptr %113, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %116, %115 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %117 = tt.load %46 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %118 = tt.addptr %113, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %118, %117 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %119 = tt.load %47 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %120 = tt.addptr %113, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %120, %119 mask %57 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
