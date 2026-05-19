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
      %47 = tt.splat %c-4 : index -> tensor<256xindex>
      %48 = arith.muli %7, %47 : tensor<256xindex>
      %49 = tt.splat %2 : index -> tensor<256xindex>
      %50 = arith.addi %48, %49 : tensor<256xindex>
      %51 = tt.splat %c1023 : index -> tensor<256xindex>
      %52 = arith.addi %50, %51 : tensor<256xindex>
      %53 = tt.splat %c1024 : index -> tensor<256xindex>
      %54 = arith.divsi %52, %53 : tensor<256xindex>
      %55 = tt.splat %arg8 : index -> tensor<256xindex>
      %56 = arith.cmpi slt, %55, %54 : tensor<256xindex>
      %57 = affine.for %arg10 = 0 to 4 iter_args(%arg11 = %arg9) -> (tensor<256xf32>) {
        %58 = tt.splat %arg10 : index -> tensor<256xindex>
        %59 = arith.addi %20, %58 : tensor<256xindex>
        %60 = arith.muli %55, %53 : tensor<256xindex>
        %61 = arith.addi %59, %60 : tensor<256xindex>
        %62 = tt.splat %1 : index -> tensor<256xindex>
        %63 = arith.muli %62, %49 : tensor<256xindex>
        %64 = arith.addi %61, %63 : tensor<256xindex>
        %65 = arith.floordivsi %58, %19 : tensor<256xindex>
        %66 = arith.addi %7, %65 : tensor<256xindex>
        %67 = tt.splat %c256 : index -> tensor<256xindex>
        %68 = arith.floordivsi %66, %67 : tensor<256xindex>
        %69 = tt.splat %c-1024 : index -> tensor<256xindex>
        %70 = arith.muli %68, %69 : tensor<256xindex>
        %71 = arith.addi %64, %70 : tensor<256xindex>
        %72 = tt.addptr %arg3, %71 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %73 = tt.load %72 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %74 = arith.addf %arg11, %73 : tensor<256xf32>
        %75 = arith.select %56, %74, %arg11 : tensor<256xi1>, tensor<256xf32>
        affine.yield %75 : tensor<256xf32>
      }
      affine.yield %57 : tensor<256xf32>
    }
    %22 = arith.addf %21, %17 : tensor<256xf32>
    %23 = tt.reduce %22 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg8: f32, %arg9: f32):
      %47 = arith.addf %arg9, %arg8 : f32
      tt.reduce.return %47 : f32
    } : (tensor<256xf32>) -> f32
    %24 = arith.divf %23, %3 : f32
    %25 = tt.mask "(d0) : (d0 == 0)"(%7) : (tensor<256xindex>) -> tensor<256xi1>
    %26 = tt.addptr %arg1, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %27 = tt.splat %26 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %28 = tt.splat %24 : f32 -> tensor<256xf32>
    tt.store %27, %28 mask %25 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %29 = affine.for %arg8 = 0 to #map()[%2] iter_args(%arg9 = %17) -> (tensor<256xf32>) {
      %47 = tt.splat %c-4 : index -> tensor<256xindex>
      %48 = arith.muli %7, %47 : tensor<256xindex>
      %49 = tt.splat %2 : index -> tensor<256xindex>
      %50 = arith.addi %48, %49 : tensor<256xindex>
      %51 = tt.splat %c1023 : index -> tensor<256xindex>
      %52 = arith.addi %50, %51 : tensor<256xindex>
      %53 = tt.splat %c1024 : index -> tensor<256xindex>
      %54 = arith.divsi %52, %53 : tensor<256xindex>
      %55 = tt.splat %arg8 : index -> tensor<256xindex>
      %56 = arith.cmpi slt, %55, %54 : tensor<256xindex>
      %57 = affine.for %arg10 = 0 to 4 iter_args(%arg11 = %arg9) -> (tensor<256xf32>) {
        %58 = tt.splat %arg10 : index -> tensor<256xindex>
        %59 = arith.addi %20, %58 : tensor<256xindex>
        %60 = arith.muli %55, %53 : tensor<256xindex>
        %61 = arith.addi %59, %60 : tensor<256xindex>
        %62 = tt.splat %1 : index -> tensor<256xindex>
        %63 = arith.muli %62, %49 : tensor<256xindex>
        %64 = arith.addi %61, %63 : tensor<256xindex>
        %65 = arith.floordivsi %58, %19 : tensor<256xindex>
        %66 = arith.addi %7, %65 : tensor<256xindex>
        %67 = tt.splat %c256 : index -> tensor<256xindex>
        %68 = arith.floordivsi %66, %67 : tensor<256xindex>
        %69 = tt.splat %c-1024 : index -> tensor<256xindex>
        %70 = arith.muli %68, %69 : tensor<256xindex>
        %71 = arith.addi %64, %70 : tensor<256xindex>
        %72 = tt.addptr %arg3, %71 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %73 = tt.load %72 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %74 = arith.subf %73, %28 : tensor<256xf32>
        %75 = arith.mulf %74, %74 : tensor<256xf32>
        %76 = arith.addf %arg11, %75 : tensor<256xf32>
        %77 = arith.select %56, %76, %arg11 : tensor<256xi1>, tensor<256xf32>
        affine.yield %77 : tensor<256xf32>
      }
      affine.yield %57 : tensor<256xf32>
    }
    %30 = arith.addf %29, %17 : tensor<256xf32>
    %31 = tt.reduce %30 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg8: f32, %arg9: f32):
      %47 = arith.addf %arg9, %arg8 : f32
      tt.reduce.return %47 : f32
    } : (tensor<256xf32>) -> f32
    %32 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
    %33 = arith.cmpi eq, %8, %32 : tensor<256xi32>
    %34 = arith.divf %31, %3 : f32
    %35 = arith.addf %34, %cst_0 : f32
    %36 = math.sqrt %35 : f32
    %37 = arith.divf %cst, %36 : f32
    %38 = tt.splat %true : i1 -> tensor<256xi1>
    %39 = arith.andi %33, %38 : tensor<256xi1>
    %40 = tt.addptr %arg2, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %41 = tt.splat %40 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %42 = tt.splat %37 : f32 -> tensor<256xf32>
    tt.store %41, %42 mask %39 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %43 = tt.addptr %6, %20 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %44 = tt.addptr %43, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %45 = tt.addptr %43, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %46 = tt.addptr %43, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg8 = 0 to #map()[%2] {
      %47 = tt.splat %c-4 : index -> tensor<256xindex>
      %48 = arith.muli %7, %47 : tensor<256xindex>
      %49 = tt.splat %2 : index -> tensor<256xindex>
      %50 = arith.addi %48, %49 : tensor<256xindex>
      %51 = tt.splat %c1023 : index -> tensor<256xindex>
      %52 = arith.addi %50, %51 : tensor<256xindex>
      %53 = tt.splat %c1024 : index -> tensor<256xindex>
      %54 = arith.divsi %52, %53 : tensor<256xindex>
      %55 = tt.splat %arg8 : index -> tensor<256xindex>
      %56 = arith.cmpi slt, %55, %54 : tensor<256xindex>
      %57 = arith.muli %arg8, %c1024 : index
      %58 = tt.splat %57 : index -> tensor<256xindex>
      %59 = arith.addi %18, %58 : tensor<256xindex>
      %60 = tt.splat %5 : index -> tensor<256xindex>
      %61 = arith.addi %59, %60 : tensor<256xindex>
      %62 = arith.muli %61, %19 : tensor<256xindex>
      %63 = arith.index_cast %62 : tensor<256xindex> to tensor<256xi64>
      %64 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %65 = arith.divsi %63, %64 : tensor<256xi64>
      %66 = tt.expand_dims %20, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %67 = tt.broadcast %66 : tensor<256x1xindex> -> tensor<256x4xindex>
      %68 = tt.make_range 0 to 4 : tensor<4xindex>
      %69 = tt.expand_dims %68, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %70 = tt.broadcast %69 : tensor<1x4xindex> -> tensor<256x4xindex>
      %71 = arith.addi %67, %70 : tensor<256x4xindex>
      %72 = tt.addptr %6, %71 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %73 = tt.expand_dims %55, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %74 = tt.broadcast %73 : tensor<256x1xindex> -> tensor<256x4xindex>
      %75 = tt.expand_dims %53, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %76 = tt.broadcast %75 : tensor<256x1xindex> -> tensor<256x4xindex>
      %77 = arith.muli %74, %76 : tensor<256x4xindex>
      %78 = arith.addi %71, %77 : tensor<256x4xindex>
      %79 = tt.splat %1 : index -> tensor<256x4xindex>
      %80 = tt.expand_dims %49, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %81 = tt.broadcast %80 : tensor<256x1xindex> -> tensor<256x4xindex>
      %82 = arith.muli %79, %81 : tensor<256x4xindex>
      %83 = arith.addi %78, %82 : tensor<256x4xindex>
      %84 = tt.expand_dims %7, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %85 = tt.broadcast %84 : tensor<256x1xindex> -> tensor<256x4xindex>
      %86 = tt.expand_dims %19, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %87 = tt.broadcast %86 : tensor<256x1xindex> -> tensor<256x4xindex>
      %88 = arith.floordivsi %70, %87 : tensor<256x4xindex>
      %89 = arith.addi %85, %88 : tensor<256x4xindex>
      %90 = tt.splat %c256 : index -> tensor<256x4xindex>
      %91 = arith.floordivsi %89, %90 : tensor<256x4xindex>
      %92 = tt.splat %c-1024 : index -> tensor<256x4xindex>
      %93 = arith.muli %91, %92 : tensor<256x4xindex>
      %94 = arith.addi %83, %93 : tensor<256x4xindex>
      %95 = tt.addptr %arg3, %94 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %96 = tt.expand_dims %56, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %97 = tt.broadcast %96 : tensor<256x1xi1> -> tensor<256x4xi1>
      %98 = tt.load %95 mask %97 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %99 = tt.expand_dims %28, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %100 = tt.broadcast %99 : tensor<256x1xf32> -> tensor<256x4xf32>
      %101 = arith.subf %98, %100 : tensor<256x4xf32>
      %102 = tt.expand_dims %42, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %103 = tt.broadcast %102 : tensor<256x1xf32> -> tensor<256x4xf32>
      %104 = arith.mulf %101, %103 : tensor<256x4xf32>
      %105 = arith.addi %78, %93 : tensor<256x4xindex>
      %106 = tt.addptr %arg4, %105 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %107 = tt.load %106 mask %97 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %108 = arith.mulf %104, %107 : tensor<256x4xf32>
      %109 = tt.addptr %arg5, %105 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %110 = tt.load %109 mask %97 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %111 = arith.addf %108, %110 : tensor<256x4xf32>
      tt.store %72, %111 mask %97 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %112 = tt.addptr %arg0, %65 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %113 = tt.load %43 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %112, %113 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %114 = tt.load %44 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %115 = tt.addptr %112, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %115, %114 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %116 = tt.load %45 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %117 = tt.addptr %112, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %117, %116 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %118 = tt.load %46 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %119 = tt.addptr %112, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %119, %118 mask %56 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
