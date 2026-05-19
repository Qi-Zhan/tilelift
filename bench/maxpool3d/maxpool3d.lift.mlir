module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_maxpool3d(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c2_i32 = arith.constant 2 : i32
    %c8_i32 = arith.constant 8 : i32
    %c4_i32 = arith.constant 4 : i32
    %c7_i32 = arith.constant 7 : i32
    %c3_i32 = arith.constant 3 : i32
    %0 = arith.divsi %arg2, %c2_i32 : i32
    %1 = arith.divsi %arg3, %c2_i32 : i32
    %2 = arith.addi %0, %c7_i32 : i32
    %3 = arith.divsi %2, %c8_i32 : i32
    %4 = arith.addi %1, %c7_i32 : i32
    %5 = arith.divsi %4, %c8_i32 : i32
    %6 = arith.addi %arg4, %c3_i32 : i32
    %7 = arith.divsi %6, %c4_i32 : i32
    %8 = arith.index_cast %3 : i32 to index
    %9 = arith.index_cast %5 : i32 to index
    %10 = arith.index_cast %7 : i32 to index
    affine.parallel (%arg6, %arg7, %arg8) = (0, 0, 0) to (symbol(%8), symbol(%9), symbol(%10)) {
      %11 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %12 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_maxpool3d_block(%11, %12, %arg2, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_maxpool3d_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 8, 8, 4>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_maxpool3d} {
    %c6 = arith.constant 6 : index
    %c3 = arith.constant 3 : index
    %c7 = arith.constant 7 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c2_i32 = arith.constant 2 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = tt.get_program_id z : i32
    %3 = tt.make_range 0 to 256 : tensor<256xindex>
    %4 = tt.splat %c7 : index -> tensor<256xindex>
    %5 = arith.andi %3, %4 : tensor<256xindex>
    %6 = arith.index_cast %0 : i32 to index
    %7 = arith.muli %6, %c8 : index
    %8 = tt.splat %7 : index -> tensor<256xindex>
    %9 = arith.addi %5, %8 : tensor<256xindex>
    %10 = tt.splat %c3 : index -> tensor<256xindex>
    %11 = arith.shrui %3, %10 : tensor<256xindex>
    %12 = arith.andi %11, %4 : tensor<256xindex>
    %13 = arith.index_cast %1 : i32 to index
    %14 = arith.muli %13, %c8 : index
    %15 = tt.splat %14 : index -> tensor<256xindex>
    %16 = arith.addi %12, %15 : tensor<256xindex>
    %17 = tt.splat %c6 : index -> tensor<256xindex>
    %18 = arith.shrui %3, %17 : tensor<256xindex>
    %19 = arith.index_cast %2 : i32 to index
    %20 = arith.muli %19, %c4 : index
    %21 = tt.splat %20 : index -> tensor<256xindex>
    %22 = arith.addi %18, %21 : tensor<256xindex>
    %23 = arith.divsi %arg3, %c2_i32 : i32
    %24 = arith.index_cast %23 : i32 to index
    %25 = tt.splat %24 : index -> tensor<256xindex>
    %26 = arith.muli %22, %25 : tensor<256xindex>
    %27 = arith.addi %16, %26 : tensor<256xindex>
    %28 = arith.divsi %arg2, %c2_i32 : i32
    %29 = arith.index_cast %28 : i32 to index
    %30 = tt.splat %29 : index -> tensor<256xindex>
    %31 = arith.muli %27, %30 : tensor<256xindex>
    %32 = arith.addi %9, %31 : tensor<256xindex>
    %33 = tt.addptr %arg1, %32 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %34 = tt.splat %cst : f32 -> tensor<256xf32>
    %35 = affine.for %arg6 = 0 to 2 iter_args(%arg7 = %34) -> (tensor<256xf32>) {
      %53 = affine.for %arg8 = 0 to 2 iter_args(%arg9 = %arg7) -> (tensor<256xf32>) {
        %54 = tt.splat %arg8 : index -> tensor<256xindex>
        %55 = tt.splat %c2 : index -> tensor<256xindex>
        %56 = arith.muli %5, %55 : tensor<256xindex>
        %57 = arith.addi %54, %56 : tensor<256xindex>
        %58 = arith.muli %6, %c16 : index
        %59 = tt.splat %58 : index -> tensor<256xindex>
        %60 = arith.addi %57, %59 : tensor<256xindex>
        %61 = tt.splat %arg6 : index -> tensor<256xindex>
        %62 = arith.muli %12, %55 : tensor<256xindex>
        %63 = arith.addi %61, %62 : tensor<256xindex>
        %64 = arith.muli %13, %c16 : index
        %65 = tt.splat %64 : index -> tensor<256xindex>
        %66 = arith.addi %63, %65 : tensor<256xindex>
        %67 = arith.index_cast %arg3 : i32 to index
        %68 = tt.splat %67 : index -> tensor<256xindex>
        %69 = arith.muli %22, %68 : tensor<256xindex>
        %70 = arith.addi %66, %69 : tensor<256xindex>
        %71 = arith.index_cast %arg2 : i32 to index
        %72 = tt.splat %71 : index -> tensor<256xindex>
        %73 = arith.muli %70, %72 : tensor<256xindex>
        %74 = arith.addi %60, %73 : tensor<256xindex>
        %75 = tt.addptr %arg0, %74 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %76 = arith.cmpi sle, %30, %9 : tensor<256xindex>
        %77 = tt.splat %true : i1 -> tensor<256xi1>
        %78 = arith.muli %1, %c8_i32 : i32
        %79 = tt.splat %78 : i32 -> tensor<256xi32>
        %80 = arith.index_cast %12 : tensor<256xindex> to tensor<256xi32>
        %81 = arith.addi %79, %80 : tensor<256xi32>
        %82 = tt.splat %23 : i32 -> tensor<256xi32>
        %83 = arith.cmpi sge, %81, %82 : tensor<256xi32>
        %84 = arith.select %76, %77, %83 : tensor<256xi1>, tensor<256xi1>
        %85 = arith.muli %2, %c4_i32 : i32
        %86 = tt.splat %85 : i32 -> tensor<256xi32>
        %87 = arith.index_cast %18 : tensor<256xindex> to tensor<256xi32>
        %88 = arith.addi %86, %87 : tensor<256xi32>
        %89 = tt.splat %arg4 : i32 -> tensor<256xi32>
        %90 = arith.cmpi sge, %88, %89 : tensor<256xi32>
        %91 = arith.select %84, %77, %90 : tensor<256xi1>, tensor<256xi1>
        %92 = arith.xori %91, %77 : tensor<256xi1>
        %93 = tt.load %75 mask %92 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %94 = arith.maximumf %arg9, %93 : tensor<256xf32>
        affine.yield %94 : tensor<256xf32>
      }
      affine.yield %53 : tensor<256xf32>
    }
    %36 = arith.cmpi sle, %30, %9 : tensor<256xindex>
    %37 = tt.splat %true : i1 -> tensor<256xi1>
    %38 = arith.muli %1, %c8_i32 : i32
    %39 = tt.splat %38 : i32 -> tensor<256xi32>
    %40 = arith.index_cast %12 : tensor<256xindex> to tensor<256xi32>
    %41 = arith.addi %39, %40 : tensor<256xi32>
    %42 = tt.splat %23 : i32 -> tensor<256xi32>
    %43 = arith.cmpi sge, %41, %42 : tensor<256xi32>
    %44 = arith.select %36, %37, %43 : tensor<256xi1>, tensor<256xi1>
    %45 = arith.muli %2, %c4_i32 : i32
    %46 = tt.splat %45 : i32 -> tensor<256xi32>
    %47 = arith.index_cast %18 : tensor<256xindex> to tensor<256xi32>
    %48 = arith.addi %46, %47 : tensor<256xi32>
    %49 = tt.splat %arg4 : i32 -> tensor<256xi32>
    %50 = arith.cmpi sge, %48, %49 : tensor<256xi32>
    %51 = arith.select %44, %37, %50 : tensor<256xi1>, tensor<256xi1>
    %52 = arith.xori %51, %37 : tensor<256xi1>
    tt.store %33, %35 mask %52 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
