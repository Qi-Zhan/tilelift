#map = affine_map<()[s0] -> ((s0 + 1023) floordiv 1024)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_rmsnorm_two_scan_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i64, %arg4: i64, %arg5: f32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.trunci %arg4 : i64 to i32
    %1 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_rmsnorm_two_scan_f32_block(%2, %3, %4, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i64, i64, f32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_rmsnorm_two_scan_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i64, %arg4: i64, %arg5: f32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_rmsnorm_two_scan_f32} {
    %cst = arith.constant 1.000000e+00 : f32
    %c4_i64 = arith.constant 4 : i64
    %c1023 = arith.constant 1023 : index
    %c-4 = arith.constant -4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c128_i32 = arith.constant 128 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c4_i32 = arith.constant 4 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1024 = arith.constant 1024 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %arg3 : i64 to index
    %2 = arith.sitofp %arg3 : i64 to f32
    %3 = arith.extsi %0 : i32 to i64
    %4 = arith.muli %3, %arg3 : i64
    %5 = arith.index_cast %4 : i64 to index
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 256>, tile.alloca, tile.ptr_id = 1 : i64} : <f32>
    %7 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %8 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 3 : i64} : <f32>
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
    %20 = tt.addptr %6, %10 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %21 = tt.splat %cst_0 : f32 -> tensor<256xf32>
    tt.store %20, %21 : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %22 = arith.index_cast %19 : tensor<256xi32> to tensor<256xindex>
    %23 = tt.splat %c4 : index -> tensor<256xindex>
    %24 = arith.muli %10, %23 : tensor<256xindex>
    %25 = tt.addptr %7, %24 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %26 = tt.addptr %25, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %27 = tt.addptr %25, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %28 = tt.addptr %25, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg6 = 0 to #map()[%1] {
      %44 = tt.splat %c-4 : index -> tensor<256xindex>
      %45 = arith.muli %10, %44 : tensor<256xindex>
      %46 = tt.splat %1 : index -> tensor<256xindex>
      %47 = arith.addi %45, %46 : tensor<256xindex>
      %48 = tt.splat %c1023 : index -> tensor<256xindex>
      %49 = arith.addi %47, %48 : tensor<256xindex>
      %50 = tt.splat %c1024 : index -> tensor<256xindex>
      %51 = arith.divsi %49, %50 : tensor<256xindex>
      %52 = tt.splat %arg6 : index -> tensor<256xindex>
      %53 = arith.cmpi slt, %52, %51 : tensor<256xindex>
      %54 = arith.muli %arg6, %c1024 : index
      %55 = tt.splat %54 : index -> tensor<256xindex>
      %56 = arith.addi %22, %55 : tensor<256xindex>
      %57 = tt.splat %5 : index -> tensor<256xindex>
      %58 = arith.addi %56, %57 : tensor<256xindex>
      %59 = arith.muli %58, %23 : tensor<256xindex>
      %60 = arith.index_cast %59 : tensor<256xindex> to tensor<256xi64>
      %61 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %62 = arith.divsi %60, %61 : tensor<256xi64>
      %63 = tt.addptr %arg0, %62 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %64 = tt.load %63 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %25, %64 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %65 = tt.addptr %63, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %66 = tt.load %65 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %26, %66 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %67 = tt.addptr %63, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %68 = tt.load %67 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %27, %68 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %69 = tt.addptr %63, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %70 = tt.load %69 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %28, %70 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      affine.for %arg7 = 0 to 4 {
        %71 = tt.splat %arg7 : index -> tensor<256xindex>
        %72 = arith.addi %24, %71 : tensor<256xindex>
        %73 = tt.addptr %7, %72 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %74 = tt.load %73 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %75 = arith.mulf %74, %74 : tensor<256xf32>
        %76 = tt.load %20 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %77 = arith.addf %76, %75 : tensor<256xf32>
        tt.store %20, %77 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %29 = tt.load %20 : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %30 = arith.addf %29, %21 : tensor<256xf32>
    %31 = tt.reduce %30 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg6: f32, %arg7: f32):
      %44 = arith.addf %arg7, %arg6 : f32
      tt.reduce.return %44 : f32
    } : (tensor<256xf32>) -> f32
    %32 = arith.divf %31, %2 : f32
    %33 = arith.addf %32, %arg5 : f32
    %34 = math.sqrt %33 : f32
    %35 = arith.divf %cst, %34 : f32
    %36 = tt.addptr %8, %24 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %37 = tt.addptr %36, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %38 = tt.addptr %36, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %39 = tt.addptr %36, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %40 = tt.addptr %9, %24 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %41 = tt.addptr %40, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %42 = tt.addptr %40, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %43 = tt.addptr %40, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg6 = 0 to #map()[%1] {
      %44 = tt.splat %c-4 : index -> tensor<256xindex>
      %45 = arith.muli %10, %44 : tensor<256xindex>
      %46 = tt.splat %1 : index -> tensor<256xindex>
      %47 = arith.addi %45, %46 : tensor<256xindex>
      %48 = tt.splat %c1023 : index -> tensor<256xindex>
      %49 = arith.addi %47, %48 : tensor<256xindex>
      %50 = tt.splat %c1024 : index -> tensor<256xindex>
      %51 = arith.divsi %49, %50 : tensor<256xindex>
      %52 = tt.splat %arg6 : index -> tensor<256xindex>
      %53 = arith.cmpi slt, %52, %51 : tensor<256xindex>
      %54 = arith.muli %arg6, %c1024 : index
      %55 = tt.splat %54 : index -> tensor<256xindex>
      %56 = arith.addi %22, %55 : tensor<256xindex>
      %57 = tt.splat %5 : index -> tensor<256xindex>
      %58 = arith.addi %56, %57 : tensor<256xindex>
      %59 = arith.muli %58, %23 : tensor<256xindex>
      %60 = arith.index_cast %59 : tensor<256xindex> to tensor<256xi64>
      %61 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %62 = arith.divsi %60, %61 : tensor<256xi64>
      %63 = tt.addptr %arg0, %62 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %64 = tt.load %63 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %25, %64 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %65 = tt.addptr %63, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %66 = tt.load %65 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %26, %66 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %67 = tt.addptr %63, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %68 = tt.load %67 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %27, %68 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %69 = tt.addptr %63, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %70 = tt.load %69 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %28, %70 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %71 = arith.muli %56, %23 : tensor<256xindex>
      %72 = arith.index_cast %71 : tensor<256xindex> to tensor<256xi64>
      %73 = arith.divsi %72, %61 : tensor<256xi64>
      %74 = tt.addptr %arg1, %73 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %75 = tt.load %74 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %36, %75 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %76 = tt.addptr %74, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %77 = tt.load %76 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %37, %77 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %78 = tt.addptr %74, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %79 = tt.load %78 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %38, %79 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %80 = tt.addptr %74, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      %81 = tt.load %80 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %39, %81 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %82 = tt.expand_dims %24, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %83 = tt.broadcast %82 : tensor<256x1xindex> -> tensor<256x4xindex>
      %84 = tt.make_range 0 to 4 : tensor<4xindex>
      %85 = tt.expand_dims %84, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %86 = tt.broadcast %85 : tensor<1x4xindex> -> tensor<256x4xindex>
      %87 = arith.addi %83, %86 : tensor<256x4xindex>
      %88 = tt.addptr %9, %87 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %89 = tt.addptr %7, %87 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %90 = tt.expand_dims %53, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %91 = tt.broadcast %90 : tensor<256x1xi1> -> tensor<256x4xi1>
      %92 = tt.load %89 mask %91 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %93 = tt.splat %35 : f32 -> tensor<256x4xf32>
      %94 = arith.mulf %92, %93 : tensor<256x4xf32>
      %95 = tt.addptr %8, %87 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %96 = tt.load %95 mask %91 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %97 = arith.mulf %94, %96 : tensor<256x4xf32>
      tt.store %88, %97 mask %91 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %98 = tt.addptr %arg2, %62 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %99 = tt.load %40 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %98, %99 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %100 = tt.load %41 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %101 = tt.addptr %98, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %101, %100 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %102 = tt.load %42 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %103 = tt.addptr %98, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %103, %102 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %104 = tt.load %43 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %105 = tt.addptr %98, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %105, %104 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
