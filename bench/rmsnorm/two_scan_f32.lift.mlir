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
    %17 = tt.splat %cst_0 : f32 -> tensor<256xf32>
    %18 = arith.index_cast %16 : tensor<256xi32> to tensor<256xindex>
    %19 = tt.splat %c4 : index -> tensor<256xindex>
    %20 = arith.muli %7, %19 : tensor<256xindex>
    %21 = affine.for %arg6 = 0 to #map()[%1] iter_args(%arg7 = %17) -> (tensor<256xf32>) {
      %32 = tt.splat %c-4 : index -> tensor<256xindex>
      %33 = arith.muli %7, %32 : tensor<256xindex>
      %34 = tt.splat %1 : index -> tensor<256xindex>
      %35 = arith.addi %33, %34 : tensor<256xindex>
      %36 = tt.splat %c1023 : index -> tensor<256xindex>
      %37 = arith.addi %35, %36 : tensor<256xindex>
      %38 = tt.splat %c1024 : index -> tensor<256xindex>
      %39 = arith.divsi %37, %38 : tensor<256xindex>
      %40 = tt.splat %arg6 : index -> tensor<256xindex>
      %41 = arith.cmpi slt, %40, %39 : tensor<256xindex>
      %42 = affine.for %arg8 = 0 to 4 iter_args(%arg9 = %arg7) -> (tensor<256xf32>) {
        %43 = tt.splat %arg8 : index -> tensor<256xindex>
        %44 = arith.addi %20, %43 : tensor<256xindex>
        %45 = arith.muli %40, %38 : tensor<256xindex>
        %46 = arith.addi %44, %45 : tensor<256xindex>
        %47 = arith.index_cast %0 : i32 to index
        %48 = tt.splat %47 : index -> tensor<256xindex>
        %49 = arith.muli %48, %34 : tensor<256xindex>
        %50 = arith.addi %46, %49 : tensor<256xindex>
        %51 = arith.floordivsi %43, %19 : tensor<256xindex>
        %52 = arith.addi %7, %51 : tensor<256xindex>
        %53 = tt.splat %c256 : index -> tensor<256xindex>
        %54 = arith.floordivsi %52, %53 : tensor<256xindex>
        %55 = tt.splat %c-1024 : index -> tensor<256xindex>
        %56 = arith.muli %54, %55 : tensor<256xindex>
        %57 = arith.addi %50, %56 : tensor<256xindex>
        %58 = tt.addptr %arg0, %57 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %59 = tt.load %58 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %60 = arith.mulf %59, %59 : tensor<256xf32>
        %61 = arith.addf %arg9, %60 : tensor<256xf32>
        %62 = arith.select %41, %61, %arg9 : tensor<256xi1>, tensor<256xf32>
        affine.yield %62 : tensor<256xf32>
      }
      affine.yield %42 : tensor<256xf32>
    }
    %22 = arith.addf %21, %17 : tensor<256xf32>
    %23 = tt.reduce %22 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg6: f32, %arg7: f32):
      %32 = arith.addf %arg7, %arg6 : f32
      tt.reduce.return %32 : f32
    } : (tensor<256xf32>) -> f32
    %24 = arith.divf %23, %2 : f32
    %25 = arith.addf %24, %arg5 : f32
    %26 = math.sqrt %25 : f32
    %27 = arith.divf %cst, %26 : f32
    %28 = tt.addptr %6, %20 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %29 = tt.addptr %28, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %30 = tt.addptr %28, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %31 = tt.addptr %28, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg6 = 0 to #map()[%1] {
      %32 = tt.splat %c-4 : index -> tensor<256xindex>
      %33 = arith.muli %7, %32 : tensor<256xindex>
      %34 = tt.splat %1 : index -> tensor<256xindex>
      %35 = arith.addi %33, %34 : tensor<256xindex>
      %36 = tt.splat %c1023 : index -> tensor<256xindex>
      %37 = arith.addi %35, %36 : tensor<256xindex>
      %38 = tt.splat %c1024 : index -> tensor<256xindex>
      %39 = arith.divsi %37, %38 : tensor<256xindex>
      %40 = tt.splat %arg6 : index -> tensor<256xindex>
      %41 = arith.cmpi slt, %40, %39 : tensor<256xindex>
      %42 = arith.muli %arg6, %c1024 : index
      %43 = tt.splat %42 : index -> tensor<256xindex>
      %44 = arith.addi %18, %43 : tensor<256xindex>
      %45 = tt.splat %5 : index -> tensor<256xindex>
      %46 = arith.addi %44, %45 : tensor<256xindex>
      %47 = arith.muli %46, %19 : tensor<256xindex>
      %48 = arith.index_cast %47 : tensor<256xindex> to tensor<256xi64>
      %49 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %50 = arith.divsi %48, %49 : tensor<256xi64>
      %51 = tt.expand_dims %20, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %52 = tt.broadcast %51 : tensor<256x1xindex> -> tensor<256x4xindex>
      %53 = tt.make_range 0 to 4 : tensor<4xindex>
      %54 = tt.expand_dims %53, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %55 = tt.broadcast %54 : tensor<1x4xindex> -> tensor<256x4xindex>
      %56 = arith.addi %52, %55 : tensor<256x4xindex>
      %57 = tt.addptr %6, %56 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %58 = tt.expand_dims %40, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %59 = tt.broadcast %58 : tensor<256x1xindex> -> tensor<256x4xindex>
      %60 = tt.expand_dims %38, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %61 = tt.broadcast %60 : tensor<256x1xindex> -> tensor<256x4xindex>
      %62 = arith.muli %59, %61 : tensor<256x4xindex>
      %63 = arith.addi %56, %62 : tensor<256x4xindex>
      %64 = tt.splat %0 : i32 -> tensor<256x4xi32>
      %65 = arith.index_cast %64 : tensor<256x4xi32> to tensor<256x4xindex>
      %66 = tt.expand_dims %34, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %67 = tt.broadcast %66 : tensor<256x1xindex> -> tensor<256x4xindex>
      %68 = arith.muli %65, %67 : tensor<256x4xindex>
      %69 = arith.addi %63, %68 : tensor<256x4xindex>
      %70 = tt.expand_dims %7, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %71 = tt.broadcast %70 : tensor<256x1xindex> -> tensor<256x4xindex>
      %72 = tt.expand_dims %19, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %73 = tt.broadcast %72 : tensor<256x1xindex> -> tensor<256x4xindex>
      %74 = arith.floordivsi %55, %73 : tensor<256x4xindex>
      %75 = arith.addi %71, %74 : tensor<256x4xindex>
      %76 = tt.splat %c256 : index -> tensor<256x4xindex>
      %77 = arith.floordivsi %75, %76 : tensor<256x4xindex>
      %78 = tt.splat %c-1024 : index -> tensor<256x4xindex>
      %79 = arith.muli %77, %78 : tensor<256x4xindex>
      %80 = arith.addi %69, %79 : tensor<256x4xindex>
      %81 = tt.addptr %arg0, %80 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %82 = tt.expand_dims %41, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %83 = tt.broadcast %82 : tensor<256x1xi1> -> tensor<256x4xi1>
      %84 = tt.load %81 mask %83 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %85 = tt.splat %27 : f32 -> tensor<256x4xf32>
      %86 = arith.mulf %84, %85 : tensor<256x4xf32>
      %87 = arith.addi %63, %79 : tensor<256x4xindex>
      %88 = tt.addptr %arg1, %87 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %89 = tt.load %88 mask %83 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %90 = arith.mulf %86, %89 : tensor<256x4xf32>
      tt.store %57, %90 mask %83 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %91 = tt.addptr %arg2, %50 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %92 = tt.load %28 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %91, %92 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %93 = tt.load %29 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %94 = tt.addptr %91, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %94, %93 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %95 = tt.load %30 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %96 = tt.addptr %91, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %96, %95 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %97 = tt.load %31 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %98 = tt.addptr %91, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %98, %97 mask %41 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
