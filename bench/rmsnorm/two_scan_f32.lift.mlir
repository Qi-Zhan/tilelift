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
  func.func @launch_hecbench_master_rmsnorm_two_scan_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i64, %arg4: i64, %arg5: f32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hecbench_master_rmsnorm_two_scan_f32} {
    %c-1024 = arith.constant -1024 : index
    %c256 = arith.constant 256 : index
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
    %19 = tt.splat %cst_0 : f32 -> tensor<256xf32>
    %20 = arith.index_cast %17 : tensor<256xi32> to tensor<256xindex>
    %21 = tt.splat %c4 : index -> tensor<256xindex>
    %22 = arith.muli %8, %21 : tensor<256xindex>
    affine.for %arg6 = 0 to #map()[%1] {
      %34 = tt.splat %c-4 : index -> tensor<256xindex>
      %35 = arith.muli %8, %34 : tensor<256xindex>
      %36 = tt.splat %1 : index -> tensor<256xindex>
      %37 = arith.addi %35, %36 : tensor<256xindex>
      %38 = tt.splat %c1023 : index -> tensor<256xindex>
      %39 = arith.addi %37, %38 : tensor<256xindex>
      %40 = tt.splat %c1024 : index -> tensor<256xindex>
      %41 = arith.divsi %39, %40 : tensor<256xindex>
      %42 = tt.splat %arg6 : index -> tensor<256xindex>
      %43 = arith.cmpi slt, %42, %41 : tensor<256xindex>
      affine.for %arg7 = 0 to 4 {
        %44 = tt.splat %arg7 : index -> tensor<256xindex>
        %45 = arith.addi %22, %44 : tensor<256xindex>
        %46 = arith.muli %42, %40 : tensor<256xindex>
        %47 = arith.addi %45, %46 : tensor<256xindex>
        %48 = arith.index_cast %0 : i32 to index
        %49 = tt.splat %48 : index -> tensor<256xindex>
        %50 = arith.muli %49, %36 : tensor<256xindex>
        %51 = arith.addi %47, %50 : tensor<256xindex>
        %52 = arith.floordivsi %44, %21 : tensor<256xindex>
        %53 = arith.addi %8, %52 : tensor<256xindex>
        %54 = tt.splat %c256 : index -> tensor<256xindex>
        %55 = arith.floordivsi %53, %54 : tensor<256xindex>
        %56 = tt.splat %c-1024 : index -> tensor<256xindex>
        %57 = arith.muli %55, %56 : tensor<256xindex>
        %58 = arith.addi %51, %57 : tensor<256xindex>
        %59 = tt.addptr %arg0, %58 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %60 = tt.load %59 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %61 = arith.mulf %60, %60 : tensor<256xf32>
        %62 = tt.load %18 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %63 = arith.addf %62, %61 : tensor<256xf32>
        tt.store %18, %63 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %23 = tt.load %18 : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %24 = arith.addf %23, %19 : tensor<256xf32>
    %25 = tt.reduce %24 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg6: f32, %arg7: f32):
      %34 = arith.addf %arg7, %arg6 : f32
      tt.reduce.return %34 : f32
    } : (tensor<256xf32>) -> f32
    %26 = arith.divf %25, %2 : f32
    %27 = arith.addf %26, %arg5 : f32
    %28 = math.sqrt %27 : f32
    %29 = arith.divf %cst, %28 : f32
    %30 = tt.addptr %7, %22 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %31 = tt.addptr %30, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %32 = tt.addptr %30, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %33 = tt.addptr %30, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg6 = 0 to #map()[%1] {
      %34 = tt.splat %c-4 : index -> tensor<256xindex>
      %35 = arith.muli %8, %34 : tensor<256xindex>
      %36 = tt.splat %1 : index -> tensor<256xindex>
      %37 = arith.addi %35, %36 : tensor<256xindex>
      %38 = tt.splat %c1023 : index -> tensor<256xindex>
      %39 = arith.addi %37, %38 : tensor<256xindex>
      %40 = tt.splat %c1024 : index -> tensor<256xindex>
      %41 = arith.divsi %39, %40 : tensor<256xindex>
      %42 = tt.splat %arg6 : index -> tensor<256xindex>
      %43 = arith.cmpi slt, %42, %41 : tensor<256xindex>
      %44 = arith.muli %arg6, %c1024 : index
      %45 = tt.splat %44 : index -> tensor<256xindex>
      %46 = arith.addi %20, %45 : tensor<256xindex>
      %47 = tt.splat %5 : index -> tensor<256xindex>
      %48 = arith.addi %46, %47 : tensor<256xindex>
      %49 = arith.muli %48, %21 : tensor<256xindex>
      %50 = arith.index_cast %49 : tensor<256xindex> to tensor<256xi64>
      %51 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %52 = arith.divsi %50, %51 : tensor<256xi64>
      %53 = tt.expand_dims %22, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %54 = tt.broadcast %53 : tensor<256x1xindex> -> tensor<256x4xindex>
      %55 = tt.make_range 0 to 4 : tensor<4xindex>
      %56 = tt.expand_dims %55, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %57 = tt.broadcast %56 : tensor<1x4xindex> -> tensor<256x4xindex>
      %58 = arith.addi %54, %57 : tensor<256x4xindex>
      %59 = tt.addptr %7, %58 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %60 = tt.expand_dims %42, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %61 = tt.broadcast %60 : tensor<256x1xindex> -> tensor<256x4xindex>
      %62 = tt.expand_dims %40, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %63 = tt.broadcast %62 : tensor<256x1xindex> -> tensor<256x4xindex>
      %64 = arith.muli %61, %63 : tensor<256x4xindex>
      %65 = arith.addi %58, %64 : tensor<256x4xindex>
      %66 = tt.splat %0 : i32 -> tensor<256x4xi32>
      %67 = arith.index_cast %66 : tensor<256x4xi32> to tensor<256x4xindex>
      %68 = tt.expand_dims %36, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %69 = tt.broadcast %68 : tensor<256x1xindex> -> tensor<256x4xindex>
      %70 = arith.muli %67, %69 : tensor<256x4xindex>
      %71 = arith.addi %65, %70 : tensor<256x4xindex>
      %72 = tt.expand_dims %8, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %73 = tt.broadcast %72 : tensor<256x1xindex> -> tensor<256x4xindex>
      %74 = tt.expand_dims %21, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %75 = tt.broadcast %74 : tensor<256x1xindex> -> tensor<256x4xindex>
      %76 = arith.floordivsi %57, %75 : tensor<256x4xindex>
      %77 = arith.addi %73, %76 : tensor<256x4xindex>
      %78 = tt.splat %c256 : index -> tensor<256x4xindex>
      %79 = arith.floordivsi %77, %78 : tensor<256x4xindex>
      %80 = tt.splat %c-1024 : index -> tensor<256x4xindex>
      %81 = arith.muli %79, %80 : tensor<256x4xindex>
      %82 = arith.addi %71, %81 : tensor<256x4xindex>
      %83 = tt.addptr %arg0, %82 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %84 = tt.expand_dims %43, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %85 = tt.broadcast %84 : tensor<256x1xi1> -> tensor<256x4xi1>
      %86 = tt.load %83 mask %85 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %87 = tt.splat %29 : f32 -> tensor<256x4xf32>
      %88 = arith.mulf %86, %87 : tensor<256x4xf32>
      %89 = arith.addi %65, %81 : tensor<256x4xindex>
      %90 = tt.addptr %arg1, %89 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %91 = tt.load %90 mask %85 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %92 = arith.mulf %88, %91 : tensor<256x4xf32>
      tt.store %59, %92 mask %85 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %93 = tt.addptr %arg2, %52 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %94 = tt.load %30 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %93, %94 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %95 = tt.load %31 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %96 = tt.addptr %93, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %96, %95 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %97 = tt.load %32 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %98 = tt.addptr %93, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %98, %97 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %99 = tt.load %33 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %100 = tt.addptr %93, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %100, %99 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
