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
    %c4_i32 = arith.constant 4 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1024 = arith.constant 1024 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg7 : i32 to index
    %3 = arith.sitofp %arg7 : i32 to f32
    %4 = tt.make_ptr {tile.alloc_shape = array<i64>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %5 = tt.make_ptr {tile.alloc_shape = array<i64>, tile.alloca, tile.ptr_id = 1 : i64} : <f32>
    %6 = arith.muli %0, %arg7 : i32
    %7 = arith.index_cast %6 : i32 to index
    %8 = tt.make_ptr {tile.alloc_shape = array<i64: 256>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %9 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %10 = tt.make_range 0 to 256 : tensor<256xindex>
    %11 = arith.index_cast %10 : tensor<256xindex> to tensor<256xi32>
    %12 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %13 = arith.divui %11, %12 : tensor<256xi32>
    %14 = arith.remui %11, %12 : tensor<256xi32>
    %15 = tt.splat %c128_i32 : i32 -> tensor<256xi32>
    %16 = arith.muli %13, %15 : tensor<256xi32>
    %17 = tt.splat %c4_i32 : i32 -> tensor<256xi32>
    %18 = arith.muli %14, %17 : tensor<256xi32>
    %19 = arith.addi %16, %18 : tensor<256xi32>
    %20 = tt.addptr %8, %10 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %21 = arith.index_cast %19 : tensor<256xi32> to tensor<256xindex>
    %22 = tt.splat %c4 : index -> tensor<256xindex>
    %23 = arith.muli %10, %22 : tensor<256xindex>
    affine.for %arg8 = 0 to #map()[%2] {
      %50 = tt.splat %c-4 : index -> tensor<256xindex>
      %51 = arith.muli %10, %50 : tensor<256xindex>
      %52 = tt.splat %2 : index -> tensor<256xindex>
      %53 = arith.addi %51, %52 : tensor<256xindex>
      %54 = tt.splat %c1023 : index -> tensor<256xindex>
      %55 = arith.addi %53, %54 : tensor<256xindex>
      %56 = tt.splat %c1024 : index -> tensor<256xindex>
      %57 = arith.divsi %55, %56 : tensor<256xindex>
      %58 = tt.splat %arg8 : index -> tensor<256xindex>
      %59 = arith.cmpi slt, %58, %57 : tensor<256xindex>
      affine.for %arg9 = 0 to 4 {
        %60 = tt.splat %arg9 : index -> tensor<256xindex>
        %61 = arith.addi %23, %60 : tensor<256xindex>
        %62 = arith.muli %58, %56 : tensor<256xindex>
        %63 = arith.addi %61, %62 : tensor<256xindex>
        %64 = tt.splat %1 : index -> tensor<256xindex>
        %65 = arith.muli %64, %52 : tensor<256xindex>
        %66 = arith.addi %63, %65 : tensor<256xindex>
        %67 = arith.floordivsi %60, %22 : tensor<256xindex>
        %68 = arith.addi %10, %67 : tensor<256xindex>
        %69 = tt.splat %c256 : index -> tensor<256xindex>
        %70 = arith.floordivsi %68, %69 : tensor<256xindex>
        %71 = tt.splat %c-1024 : index -> tensor<256xindex>
        %72 = arith.muli %70, %71 : tensor<256xindex>
        %73 = arith.addi %66, %72 : tensor<256xindex>
        %74 = tt.addptr %arg3, %73 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %75 = tt.load %74 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %76 = tt.load %20 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %77 = arith.addf %76, %75 : tensor<256xf32>
        tt.store %20, %77 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %24 = tt.addptr %5, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %25 = tt.load %24 : !tt.ptr<f32> -> f32
    %26 = arith.divf %25, %3 : f32
    %27 = tt.mask "(d0) : (d0 == 0)"(%10) : (tensor<256xindex>) -> tensor<256xi1>
    %28 = tt.addptr %arg1, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %29 = tt.splat %28 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %30 = tt.splat %26 : f32 -> tensor<256xf32>
    tt.store %29, %30 mask %27 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    affine.for %arg8 = 0 to #map()[%2] {
      %50 = tt.splat %c-4 : index -> tensor<256xindex>
      %51 = arith.muli %10, %50 : tensor<256xindex>
      %52 = tt.splat %2 : index -> tensor<256xindex>
      %53 = arith.addi %51, %52 : tensor<256xindex>
      %54 = tt.splat %c1023 : index -> tensor<256xindex>
      %55 = arith.addi %53, %54 : tensor<256xindex>
      %56 = tt.splat %c1024 : index -> tensor<256xindex>
      %57 = arith.divsi %55, %56 : tensor<256xindex>
      %58 = tt.splat %arg8 : index -> tensor<256xindex>
      %59 = arith.cmpi slt, %58, %57 : tensor<256xindex>
      affine.for %arg9 = 0 to 4 {
        %60 = tt.splat %arg9 : index -> tensor<256xindex>
        %61 = arith.addi %23, %60 : tensor<256xindex>
        %62 = arith.muli %58, %56 : tensor<256xindex>
        %63 = arith.addi %61, %62 : tensor<256xindex>
        %64 = tt.splat %1 : index -> tensor<256xindex>
        %65 = arith.muli %64, %52 : tensor<256xindex>
        %66 = arith.addi %63, %65 : tensor<256xindex>
        %67 = arith.floordivsi %60, %22 : tensor<256xindex>
        %68 = arith.addi %10, %67 : tensor<256xindex>
        %69 = tt.splat %c256 : index -> tensor<256xindex>
        %70 = arith.floordivsi %68, %69 : tensor<256xindex>
        %71 = tt.splat %c-1024 : index -> tensor<256xindex>
        %72 = arith.muli %70, %71 : tensor<256xindex>
        %73 = arith.addi %66, %72 : tensor<256xindex>
        %74 = tt.addptr %arg3, %73 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %75 = tt.load %74 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %76 = arith.subf %75, %30 : tensor<256xf32>
        %77 = arith.mulf %76, %76 : tensor<256xf32>
        %78 = tt.load %20 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %79 = arith.addf %78, %77 : tensor<256xf32>
        tt.store %20, %79 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %31 = tt.addptr %4, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %32 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
    %33 = arith.cmpi eq, %11, %32 : tensor<256xi32>
    %34 = tt.load %24 : !tt.ptr<f32> -> f32
    %35 = arith.divf %34, %3 : f32
    %36 = tt.load %31 : !tt.ptr<f32> -> f32
    %37 = arith.divf %36, %3 : f32
    %38 = arith.addf %37, %cst_0 : f32
    %39 = math.sqrt %38 : f32
    %40 = arith.divf %cst, %39 : f32
    %41 = tt.splat %true : i1 -> tensor<256xi1>
    %42 = arith.andi %33, %41 : tensor<256xi1>
    %43 = tt.addptr %arg2, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %44 = tt.splat %43 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %45 = tt.splat %40 : f32 -> tensor<256xf32>
    tt.store %44, %45 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %46 = tt.addptr %9, %23 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %47 = tt.addptr %46, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %48 = tt.addptr %46, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %49 = tt.addptr %46, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg8 = 0 to #map()[%2] {
      %50 = tt.splat %c-4 : index -> tensor<256xindex>
      %51 = arith.muli %10, %50 : tensor<256xindex>
      %52 = tt.splat %2 : index -> tensor<256xindex>
      %53 = arith.addi %51, %52 : tensor<256xindex>
      %54 = tt.splat %c1023 : index -> tensor<256xindex>
      %55 = arith.addi %53, %54 : tensor<256xindex>
      %56 = tt.splat %c1024 : index -> tensor<256xindex>
      %57 = arith.divsi %55, %56 : tensor<256xindex>
      %58 = tt.splat %arg8 : index -> tensor<256xindex>
      %59 = arith.cmpi slt, %58, %57 : tensor<256xindex>
      %60 = arith.muli %arg8, %c1024 : index
      %61 = tt.splat %60 : index -> tensor<256xindex>
      %62 = arith.addi %21, %61 : tensor<256xindex>
      %63 = tt.splat %7 : index -> tensor<256xindex>
      %64 = arith.addi %62, %63 : tensor<256xindex>
      %65 = arith.muli %64, %22 : tensor<256xindex>
      %66 = arith.index_cast %65 : tensor<256xindex> to tensor<256xi64>
      %67 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %68 = arith.divsi %66, %67 : tensor<256xi64>
      %69 = tt.expand_dims %23, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %70 = tt.broadcast %69 : tensor<256x1xindex> -> tensor<256x4xindex>
      %71 = tt.make_range 0 to 4 : tensor<4xindex>
      %72 = tt.expand_dims %71, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %73 = tt.broadcast %72 : tensor<1x4xindex> -> tensor<256x4xindex>
      %74 = arith.addi %70, %73 : tensor<256x4xindex>
      %75 = tt.addptr %9, %74 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %76 = tt.expand_dims %58, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %77 = tt.broadcast %76 : tensor<256x1xindex> -> tensor<256x4xindex>
      %78 = tt.expand_dims %56, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %79 = tt.broadcast %78 : tensor<256x1xindex> -> tensor<256x4xindex>
      %80 = arith.muli %77, %79 : tensor<256x4xindex>
      %81 = arith.addi %74, %80 : tensor<256x4xindex>
      %82 = tt.splat %1 : index -> tensor<256x4xindex>
      %83 = tt.expand_dims %52, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %84 = tt.broadcast %83 : tensor<256x1xindex> -> tensor<256x4xindex>
      %85 = arith.muli %82, %84 : tensor<256x4xindex>
      %86 = arith.addi %81, %85 : tensor<256x4xindex>
      %87 = tt.expand_dims %10, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %88 = tt.broadcast %87 : tensor<256x1xindex> -> tensor<256x4xindex>
      %89 = tt.expand_dims %22, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %90 = tt.broadcast %89 : tensor<256x1xindex> -> tensor<256x4xindex>
      %91 = arith.floordivsi %73, %90 : tensor<256x4xindex>
      %92 = arith.addi %88, %91 : tensor<256x4xindex>
      %93 = tt.splat %c256 : index -> tensor<256x4xindex>
      %94 = arith.floordivsi %92, %93 : tensor<256x4xindex>
      %95 = tt.splat %c-1024 : index -> tensor<256x4xindex>
      %96 = arith.muli %94, %95 : tensor<256x4xindex>
      %97 = arith.addi %86, %96 : tensor<256x4xindex>
      %98 = tt.addptr %arg3, %97 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %99 = tt.expand_dims %59, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %100 = tt.broadcast %99 : tensor<256x1xi1> -> tensor<256x4xi1>
      %101 = tt.load %98 mask %100 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %102 = tt.splat %35 : f32 -> tensor<256x4xf32>
      %103 = arith.subf %101, %102 : tensor<256x4xf32>
      %104 = tt.expand_dims %45, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %105 = tt.broadcast %104 : tensor<256x1xf32> -> tensor<256x4xf32>
      %106 = arith.mulf %103, %105 : tensor<256x4xf32>
      %107 = arith.addi %81, %96 : tensor<256x4xindex>
      %108 = tt.addptr %arg4, %107 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %109 = tt.load %108 mask %100 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %110 = arith.mulf %106, %109 : tensor<256x4xf32>
      %111 = tt.addptr %arg5, %107 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %112 = tt.load %111 mask %100 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %113 = arith.addf %110, %112 : tensor<256x4xf32>
      tt.store %75, %113 mask %100 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %114 = tt.addptr %arg0, %68 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %115 = tt.load %46 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %114, %115 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %116 = tt.load %47 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %117 = tt.addptr %114, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %117, %116 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %118 = tt.load %48 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %119 = tt.addptr %114, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %119, %118 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %120 = tt.load %49 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %121 = tt.addptr %114, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %121, %120 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
