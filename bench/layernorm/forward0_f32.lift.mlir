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
  func.func @launch_hecbench_master_layernorm_forward0_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<f32>, %arg6: i32, %arg7: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hecbench_master_layernorm_forward0_f32} {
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
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 256>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %7 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %8 = tt.make_range 0 to 256 : tensor<256xindex>
    %9 = arith.index_cast %8 : tensor<256xindex> to tensor<256xi32>
    %10 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %11 = arith.divui %9, %10 : tensor<256xi32>
    %12 = arith.remui %9, %10 : tensor<256xi32>
    %13 = tt.splat %c128_i32 : i32 -> tensor<256xi32>
    %14 = arith.muli %11, %13 : tensor<256xi32>
    %15 = tt.splat %c4_i32 : i32 -> tensor<256xi32>
    %16 = arith.muli %12, %15 : tensor<256xi32>
    %17 = arith.addi %14, %16 : tensor<256xi32>
    %18 = tt.addptr %6, %8 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %19 = tt.splat %cst_1 : f32 -> tensor<256xf32>
    %20 = arith.index_cast %17 : tensor<256xi32> to tensor<256xindex>
    %21 = tt.splat %c4 : index -> tensor<256xindex>
    %22 = arith.muli %8, %21 : tensor<256xindex>
    affine.for %arg8 = 0 to #map()[%2] {
      %49 = tt.splat %c-4 : index -> tensor<256xindex>
      %50 = arith.muli %8, %49 : tensor<256xindex>
      %51 = tt.splat %2 : index -> tensor<256xindex>
      %52 = arith.addi %50, %51 : tensor<256xindex>
      %53 = tt.splat %c1023 : index -> tensor<256xindex>
      %54 = arith.addi %52, %53 : tensor<256xindex>
      %55 = tt.splat %c1024 : index -> tensor<256xindex>
      %56 = arith.divsi %54, %55 : tensor<256xindex>
      %57 = tt.splat %arg8 : index -> tensor<256xindex>
      %58 = arith.cmpi slt, %57, %56 : tensor<256xindex>
      affine.for %arg9 = 0 to 4 {
        %59 = tt.splat %arg9 : index -> tensor<256xindex>
        %60 = arith.addi %22, %59 : tensor<256xindex>
        %61 = arith.muli %57, %55 : tensor<256xindex>
        %62 = arith.addi %60, %61 : tensor<256xindex>
        %63 = tt.splat %1 : index -> tensor<256xindex>
        %64 = arith.muli %63, %51 : tensor<256xindex>
        %65 = arith.addi %62, %64 : tensor<256xindex>
        %66 = arith.floordivsi %59, %21 : tensor<256xindex>
        %67 = arith.addi %8, %66 : tensor<256xindex>
        %68 = tt.splat %c256 : index -> tensor<256xindex>
        %69 = arith.floordivsi %67, %68 : tensor<256xindex>
        %70 = tt.splat %c-1024 : index -> tensor<256xindex>
        %71 = arith.muli %69, %70 : tensor<256xindex>
        %72 = arith.addi %65, %71 : tensor<256xindex>
        %73 = tt.addptr %arg3, %72 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %74 = tt.load %73 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %75 = tt.load %18 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %76 = arith.addf %75, %74 : tensor<256xf32>
        tt.store %18, %76 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %23 = tt.load %18 : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %24 = arith.addf %23, %19 : tensor<256xf32>
    %25 = tt.reduce %24 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg8: f32, %arg9: f32):
      %49 = arith.addf %arg9, %arg8 : f32
      tt.reduce.return %49 : f32
    } : (tensor<256xf32>) -> f32
    %26 = arith.divf %25, %3 : f32
    %27 = tt.mask "(d0) : (d0 == 0)"(%8) : (tensor<256xindex>) -> tensor<256xi1>
    %28 = tt.addptr %arg1, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %29 = tt.splat %28 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %30 = tt.splat %26 : f32 -> tensor<256xf32>
    tt.store %29, %30 mask %27 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    affine.for %arg8 = 0 to #map()[%2] {
      %49 = tt.splat %c-4 : index -> tensor<256xindex>
      %50 = arith.muli %8, %49 : tensor<256xindex>
      %51 = tt.splat %2 : index -> tensor<256xindex>
      %52 = arith.addi %50, %51 : tensor<256xindex>
      %53 = tt.splat %c1023 : index -> tensor<256xindex>
      %54 = arith.addi %52, %53 : tensor<256xindex>
      %55 = tt.splat %c1024 : index -> tensor<256xindex>
      %56 = arith.divsi %54, %55 : tensor<256xindex>
      %57 = tt.splat %arg8 : index -> tensor<256xindex>
      %58 = arith.cmpi slt, %57, %56 : tensor<256xindex>
      affine.for %arg9 = 0 to 4 {
        %59 = tt.splat %arg9 : index -> tensor<256xindex>
        %60 = arith.addi %22, %59 : tensor<256xindex>
        %61 = arith.muli %57, %55 : tensor<256xindex>
        %62 = arith.addi %60, %61 : tensor<256xindex>
        %63 = tt.splat %1 : index -> tensor<256xindex>
        %64 = arith.muli %63, %51 : tensor<256xindex>
        %65 = arith.addi %62, %64 : tensor<256xindex>
        %66 = arith.floordivsi %59, %21 : tensor<256xindex>
        %67 = arith.addi %8, %66 : tensor<256xindex>
        %68 = tt.splat %c256 : index -> tensor<256xindex>
        %69 = arith.floordivsi %67, %68 : tensor<256xindex>
        %70 = tt.splat %c-1024 : index -> tensor<256xindex>
        %71 = arith.muli %69, %70 : tensor<256xindex>
        %72 = arith.addi %65, %71 : tensor<256xindex>
        %73 = tt.addptr %arg3, %72 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %74 = tt.load %73 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %75 = arith.subf %74, %30 : tensor<256xf32>
        %76 = arith.mulf %75, %75 : tensor<256xf32>
        %77 = tt.load %18 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %78 = arith.addf %77, %76 : tensor<256xf32>
        tt.store %18, %78 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %31 = tt.load %18 : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %32 = arith.addf %31, %19 : tensor<256xf32>
    %33 = tt.reduce %32 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg8: f32, %arg9: f32):
      %49 = arith.addf %arg9, %arg8 : f32
      tt.reduce.return %49 : f32
    } : (tensor<256xf32>) -> f32
    %34 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
    %35 = arith.cmpi eq, %9, %34 : tensor<256xi32>
    %36 = arith.divf %33, %3 : f32
    %37 = arith.addf %36, %cst_0 : f32
    %38 = math.sqrt %37 : f32
    %39 = arith.divf %cst, %38 : f32
    %40 = tt.splat %true : i1 -> tensor<256xi1>
    %41 = arith.andi %35, %40 : tensor<256xi1>
    %42 = tt.addptr %arg2, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %43 = tt.splat %42 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %44 = tt.splat %39 : f32 -> tensor<256xf32>
    tt.store %43, %44 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %45 = tt.addptr %7, %22 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %46 = tt.addptr %45, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %47 = tt.addptr %45, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %48 = tt.addptr %45, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg8 = 0 to #map()[%2] {
      %49 = tt.splat %c-4 : index -> tensor<256xindex>
      %50 = arith.muli %8, %49 : tensor<256xindex>
      %51 = tt.splat %2 : index -> tensor<256xindex>
      %52 = arith.addi %50, %51 : tensor<256xindex>
      %53 = tt.splat %c1023 : index -> tensor<256xindex>
      %54 = arith.addi %52, %53 : tensor<256xindex>
      %55 = tt.splat %c1024 : index -> tensor<256xindex>
      %56 = arith.divsi %54, %55 : tensor<256xindex>
      %57 = tt.splat %arg8 : index -> tensor<256xindex>
      %58 = arith.cmpi slt, %57, %56 : tensor<256xindex>
      %59 = arith.muli %arg8, %c1024 : index
      %60 = tt.splat %59 : index -> tensor<256xindex>
      %61 = arith.addi %20, %60 : tensor<256xindex>
      %62 = tt.splat %5 : index -> tensor<256xindex>
      %63 = arith.addi %61, %62 : tensor<256xindex>
      %64 = arith.muli %63, %21 : tensor<256xindex>
      %65 = arith.index_cast %64 : tensor<256xindex> to tensor<256xi64>
      %66 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %67 = arith.divsi %65, %66 : tensor<256xi64>
      %68 = tt.expand_dims %22, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %69 = tt.broadcast %68 : tensor<256x1xindex> -> tensor<256x4xindex>
      %70 = tt.make_range 0 to 4 : tensor<4xindex>
      %71 = tt.expand_dims %70, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %72 = tt.broadcast %71 : tensor<1x4xindex> -> tensor<256x4xindex>
      %73 = arith.addi %69, %72 : tensor<256x4xindex>
      %74 = tt.addptr %7, %73 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %75 = tt.expand_dims %57, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %76 = tt.broadcast %75 : tensor<256x1xindex> -> tensor<256x4xindex>
      %77 = tt.expand_dims %55, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %78 = tt.broadcast %77 : tensor<256x1xindex> -> tensor<256x4xindex>
      %79 = arith.muli %76, %78 : tensor<256x4xindex>
      %80 = arith.addi %73, %79 : tensor<256x4xindex>
      %81 = tt.splat %1 : index -> tensor<256x4xindex>
      %82 = tt.expand_dims %51, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %83 = tt.broadcast %82 : tensor<256x1xindex> -> tensor<256x4xindex>
      %84 = arith.muli %81, %83 : tensor<256x4xindex>
      %85 = arith.addi %80, %84 : tensor<256x4xindex>
      %86 = tt.expand_dims %8, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %87 = tt.broadcast %86 : tensor<256x1xindex> -> tensor<256x4xindex>
      %88 = tt.expand_dims %21, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %89 = tt.broadcast %88 : tensor<256x1xindex> -> tensor<256x4xindex>
      %90 = arith.floordivsi %72, %89 : tensor<256x4xindex>
      %91 = arith.addi %87, %90 : tensor<256x4xindex>
      %92 = tt.splat %c256 : index -> tensor<256x4xindex>
      %93 = arith.floordivsi %91, %92 : tensor<256x4xindex>
      %94 = tt.splat %c-1024 : index -> tensor<256x4xindex>
      %95 = arith.muli %93, %94 : tensor<256x4xindex>
      %96 = arith.addi %85, %95 : tensor<256x4xindex>
      %97 = tt.addptr %arg3, %96 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %98 = tt.expand_dims %58, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %99 = tt.broadcast %98 : tensor<256x1xi1> -> tensor<256x4xi1>
      %100 = tt.load %97 mask %99 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %101 = tt.expand_dims %30, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %102 = tt.broadcast %101 : tensor<256x1xf32> -> tensor<256x4xf32>
      %103 = arith.subf %100, %102 : tensor<256x4xf32>
      %104 = tt.expand_dims %44, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %105 = tt.broadcast %104 : tensor<256x1xf32> -> tensor<256x4xf32>
      %106 = arith.mulf %103, %105 : tensor<256x4xf32>
      %107 = arith.addi %80, %95 : tensor<256x4xindex>
      %108 = tt.addptr %arg4, %107 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %109 = tt.load %108 mask %99 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %110 = arith.mulf %106, %109 : tensor<256x4xf32>
      %111 = tt.addptr %arg5, %107 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %112 = tt.load %111 mask %99 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %113 = arith.addf %110, %112 : tensor<256x4xf32>
      tt.store %74, %113 mask %99 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %114 = tt.addptr %arg0, %67 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %115 = tt.load %45 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %114, %115 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %116 = tt.load %46 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %117 = tt.addptr %114, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %117, %116 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %118 = tt.load %47 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %119 = tt.addptr %114, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %119, %118 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %120 = tt.load %48 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %121 = tt.addptr %114, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %121, %120 mask %58 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
