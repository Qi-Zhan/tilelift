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
    %c0 = arith.constant 0 : index
    %c4_i64 = arith.constant 4 : i64
    %c1023 = arith.constant 1023 : index
    %c-4 = arith.constant -4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c128_i32 = arith.constant 128 : i32
    %c4_i32 = arith.constant 4 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1024 = arith.constant 1024 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %arg3 : i64 to index
    %2 = arith.sitofp %arg3 : i64 to f32
    %3 = tt.make_ptr {tile.alloc_shape = array<i64>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %4 = arith.extsi %0 : i32 to i64
    %5 = arith.muli %4, %arg3 : i64
    %6 = arith.index_cast %5 : i64 to index
    %7 = tt.make_ptr {tile.alloc_shape = array<i64: 256>, tile.alloca, tile.ptr_id = 1 : i64} : <f32>
    %8 = tt.make_ptr {tile.alloc_shape = array<i64: 256, 4>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %9 = tt.make_range 0 to 256 : tensor<256xindex>
    %10 = arith.index_cast %9 : tensor<256xindex> to tensor<256xi32>
    %11 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %12 = arith.divui %10, %11 : tensor<256xi32>
    %13 = arith.remui %10, %11 : tensor<256xi32>
    %14 = tt.splat %c128_i32 : i32 -> tensor<256xi32>
    %15 = arith.muli %12, %14 : tensor<256xi32>
    %16 = tt.splat %c4_i32 : i32 -> tensor<256xi32>
    %17 = arith.muli %13, %16 : tensor<256xi32>
    %18 = arith.addi %15, %17 : tensor<256xi32>
    %19 = tt.addptr %7, %9 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %20 = arith.index_cast %18 : tensor<256xi32> to tensor<256xindex>
    %21 = tt.splat %c4 : index -> tensor<256xindex>
    %22 = arith.muli %9, %21 : tensor<256xindex>
    affine.for %arg6 = 0 to #map()[%1] {
      %33 = tt.splat %c-4 : index -> tensor<256xindex>
      %34 = arith.muli %9, %33 : tensor<256xindex>
      %35 = tt.splat %1 : index -> tensor<256xindex>
      %36 = arith.addi %34, %35 : tensor<256xindex>
      %37 = tt.splat %c1023 : index -> tensor<256xindex>
      %38 = arith.addi %36, %37 : tensor<256xindex>
      %39 = tt.splat %c1024 : index -> tensor<256xindex>
      %40 = arith.divsi %38, %39 : tensor<256xindex>
      %41 = tt.splat %arg6 : index -> tensor<256xindex>
      %42 = arith.cmpi slt, %41, %40 : tensor<256xindex>
      affine.for %arg7 = 0 to 4 {
        %43 = tt.splat %arg7 : index -> tensor<256xindex>
        %44 = arith.addi %22, %43 : tensor<256xindex>
        %45 = arith.muli %41, %39 : tensor<256xindex>
        %46 = arith.addi %44, %45 : tensor<256xindex>
        %47 = arith.index_cast %0 : i32 to index
        %48 = tt.splat %47 : index -> tensor<256xindex>
        %49 = arith.muli %48, %35 : tensor<256xindex>
        %50 = arith.addi %46, %49 : tensor<256xindex>
        %51 = arith.floordivsi %43, %21 : tensor<256xindex>
        %52 = arith.addi %9, %51 : tensor<256xindex>
        %53 = tt.splat %c256 : index -> tensor<256xindex>
        %54 = arith.floordivsi %52, %53 : tensor<256xindex>
        %55 = tt.splat %c-1024 : index -> tensor<256xindex>
        %56 = arith.muli %54, %55 : tensor<256xindex>
        %57 = arith.addi %50, %56 : tensor<256xindex>
        %58 = tt.addptr %arg0, %57 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %59 = tt.load %58 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %60 = arith.mulf %59, %59 : tensor<256xf32>
        %61 = tt.load %19 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %62 = arith.addf %61, %60 : tensor<256xf32>
        tt.store %19, %62 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      }
    }
    %23 = tt.addptr %3, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %24 = tt.load %23 : !tt.ptr<f32> -> f32
    %25 = arith.divf %24, %2 : f32
    %26 = arith.addf %25, %arg5 : f32
    %27 = math.sqrt %26 : f32
    %28 = arith.divf %cst, %27 : f32
    %29 = tt.addptr %8, %22 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %30 = tt.addptr %29, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %31 = tt.addptr %29, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    %32 = tt.addptr %29, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
    affine.for %arg6 = 0 to #map()[%1] {
      %33 = tt.splat %c-4 : index -> tensor<256xindex>
      %34 = arith.muli %9, %33 : tensor<256xindex>
      %35 = tt.splat %1 : index -> tensor<256xindex>
      %36 = arith.addi %34, %35 : tensor<256xindex>
      %37 = tt.splat %c1023 : index -> tensor<256xindex>
      %38 = arith.addi %36, %37 : tensor<256xindex>
      %39 = tt.splat %c1024 : index -> tensor<256xindex>
      %40 = arith.divsi %38, %39 : tensor<256xindex>
      %41 = tt.splat %arg6 : index -> tensor<256xindex>
      %42 = arith.cmpi slt, %41, %40 : tensor<256xindex>
      %43 = arith.muli %arg6, %c1024 : index
      %44 = tt.splat %43 : index -> tensor<256xindex>
      %45 = arith.addi %20, %44 : tensor<256xindex>
      %46 = tt.splat %6 : index -> tensor<256xindex>
      %47 = arith.addi %45, %46 : tensor<256xindex>
      %48 = arith.muli %47, %21 : tensor<256xindex>
      %49 = arith.index_cast %48 : tensor<256xindex> to tensor<256xi64>
      %50 = tt.splat %c4_i64 : i64 -> tensor<256xi64>
      %51 = arith.divsi %49, %50 : tensor<256xi64>
      %52 = tt.expand_dims %22, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %53 = tt.broadcast %52 : tensor<256x1xindex> -> tensor<256x4xindex>
      %54 = tt.make_range 0 to 4 : tensor<4xindex>
      %55 = tt.expand_dims %54, 0 : tensor<4xindex> -> tensor<1x4xindex>
      %56 = tt.broadcast %55 : tensor<1x4xindex> -> tensor<256x4xindex>
      %57 = arith.addi %53, %56 : tensor<256x4xindex>
      %58 = tt.addptr %8, %57 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %59 = tt.expand_dims %41, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %60 = tt.broadcast %59 : tensor<256x1xindex> -> tensor<256x4xindex>
      %61 = tt.expand_dims %39, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %62 = tt.broadcast %61 : tensor<256x1xindex> -> tensor<256x4xindex>
      %63 = arith.muli %60, %62 : tensor<256x4xindex>
      %64 = arith.addi %57, %63 : tensor<256x4xindex>
      %65 = tt.splat %0 : i32 -> tensor<256x4xi32>
      %66 = arith.index_cast %65 : tensor<256x4xi32> to tensor<256x4xindex>
      %67 = tt.expand_dims %35, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %68 = tt.broadcast %67 : tensor<256x1xindex> -> tensor<256x4xindex>
      %69 = arith.muli %66, %68 : tensor<256x4xindex>
      %70 = arith.addi %64, %69 : tensor<256x4xindex>
      %71 = tt.expand_dims %9, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %72 = tt.broadcast %71 : tensor<256x1xindex> -> tensor<256x4xindex>
      %73 = tt.expand_dims %21, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %74 = tt.broadcast %73 : tensor<256x1xindex> -> tensor<256x4xindex>
      %75 = arith.floordivsi %56, %74 : tensor<256x4xindex>
      %76 = arith.addi %72, %75 : tensor<256x4xindex>
      %77 = tt.splat %c256 : index -> tensor<256x4xindex>
      %78 = arith.floordivsi %76, %77 : tensor<256x4xindex>
      %79 = tt.splat %c-1024 : index -> tensor<256x4xindex>
      %80 = arith.muli %78, %79 : tensor<256x4xindex>
      %81 = arith.addi %70, %80 : tensor<256x4xindex>
      %82 = tt.addptr %arg0, %81 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %83 = tt.expand_dims %42, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %84 = tt.broadcast %83 : tensor<256x1xi1> -> tensor<256x4xi1>
      %85 = tt.load %82 mask %84 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %86 = tt.splat %28 : f32 -> tensor<256x4xf32>
      %87 = arith.mulf %85, %86 : tensor<256x4xf32>
      %88 = arith.addi %64, %80 : tensor<256x4xindex>
      %89 = tt.addptr %arg1, %88 : !tt.ptr<f32>, tensor<256x4xindex> -> tensor<256x4x!tt.ptr<f32>>
      %90 = tt.load %89 mask %84 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
      %91 = arith.mulf %87, %90 : tensor<256x4xf32>
      tt.store %58, %91 mask %84 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
      %92 = tt.addptr %arg2, %51 : !tt.ptr<f32>, tensor<256xi64> -> tensor<256x!tt.ptr<f32>>
      %93 = tt.load %29 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      tt.store %92, %93 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %94 = tt.load %30 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %95 = tt.addptr %92, %c1 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %95, %94 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %96 = tt.load %31 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %97 = tt.addptr %92, %c2 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %97, %96 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      %98 = tt.load %32 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %99 = tt.addptr %92, %c3 : tensor<256x!tt.ptr<f32>>, index -> tensor<256x!tt.ptr<f32>>
      tt.store %99, %98 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
