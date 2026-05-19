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
    %c8 = arith.constant 8 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %c2 = arith.constant 2 : index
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
      %54 = affine.for %arg8 = 0 to 2 iter_args(%arg9 = %arg7) -> (tensor<256xf32>) {
        %55 = tt.splat %arg8 : index -> tensor<256xindex>
        %56 = tt.splat %c2 : index -> tensor<256xindex>
        %57 = arith.muli %5, %56 : tensor<256xindex>
        %58 = arith.addi %55, %57 : tensor<256xindex>
        %59 = arith.muli %6, %c16 : index
        %60 = tt.splat %59 : index -> tensor<256xindex>
        %61 = arith.addi %58, %60 : tensor<256xindex>
        %62 = tt.splat %arg6 : index -> tensor<256xindex>
        %63 = arith.muli %12, %56 : tensor<256xindex>
        %64 = arith.addi %62, %63 : tensor<256xindex>
        %65 = arith.muli %13, %c16 : index
        %66 = tt.splat %65 : index -> tensor<256xindex>
        %67 = arith.addi %64, %66 : tensor<256xindex>
        %68 = arith.index_cast %arg3 : i32 to index
        %69 = tt.splat %68 : index -> tensor<256xindex>
        %70 = arith.muli %22, %69 : tensor<256xindex>
        %71 = arith.addi %67, %70 : tensor<256xindex>
        %72 = arith.index_cast %arg2 : i32 to index
        %73 = tt.splat %72 : index -> tensor<256xindex>
        %74 = arith.muli %71, %73 : tensor<256xindex>
        %75 = arith.addi %61, %74 : tensor<256xindex>
        %76 = tt.addptr %arg0, %75 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
        %77 = tt.splat %6 : index -> tensor<256xindex>
        %78 = tt.mask "(d0)[s0, s1] : (d0 + s1 * 8 - s0 >= 0)"(%5, %30, %77) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
        %79 = tt.splat %true : i1 -> tensor<256xi1>
        %80 = arith.muli %1, %c8_i32 : i32
        %81 = tt.splat %80 : i32 -> tensor<256xi32>
        %82 = arith.index_cast %12 : tensor<256xindex> to tensor<256xi32>
        %83 = arith.addi %81, %82 : tensor<256xi32>
        %84 = tt.splat %23 : i32 -> tensor<256xi32>
        %85 = arith.cmpi sge, %83, %84 : tensor<256xi32>
        %86 = arith.select %78, %79, %85 : tensor<256xi1>, tensor<256xi1>
        %87 = arith.muli %2, %c4_i32 : i32
        %88 = tt.splat %87 : i32 -> tensor<256xi32>
        %89 = arith.index_cast %18 : tensor<256xindex> to tensor<256xi32>
        %90 = arith.addi %88, %89 : tensor<256xi32>
        %91 = tt.splat %arg4 : i32 -> tensor<256xi32>
        %92 = arith.cmpi sge, %90, %91 : tensor<256xi32>
        %93 = arith.select %86, %79, %92 : tensor<256xi1>, tensor<256xi1>
        %94 = arith.xori %93, %79 : tensor<256xi1>
        %95 = tt.load %76 mask %94 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
        %96 = arith.maximumf %arg9, %95 : tensor<256xf32>
        affine.yield %96 : tensor<256xf32>
      }
      affine.yield %54 : tensor<256xf32>
    }
    %36 = tt.splat %6 : index -> tensor<256xindex>
    %37 = tt.mask "(d0)[s0, s1] : (d0 + s1 * 8 - s0 >= 0)"(%5, %30, %36) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %38 = tt.splat %true : i1 -> tensor<256xi1>
    %39 = arith.muli %1, %c8_i32 : i32
    %40 = tt.splat %39 : i32 -> tensor<256xi32>
    %41 = arith.index_cast %12 : tensor<256xindex> to tensor<256xi32>
    %42 = arith.addi %40, %41 : tensor<256xi32>
    %43 = tt.splat %23 : i32 -> tensor<256xi32>
    %44 = arith.cmpi sge, %42, %43 : tensor<256xi32>
    %45 = arith.select %37, %38, %44 : tensor<256xi1>, tensor<256xi1>
    %46 = arith.muli %2, %c4_i32 : i32
    %47 = tt.splat %46 : i32 -> tensor<256xi32>
    %48 = arith.index_cast %18 : tensor<256xindex> to tensor<256xi32>
    %49 = arith.addi %47, %48 : tensor<256xi32>
    %50 = tt.splat %arg4 : i32 -> tensor<256xi32>
    %51 = arith.cmpi sge, %49, %50 : tensor<256xi32>
    %52 = arith.select %45, %38, %51 : tensor<256xi1>, tensor<256xi1>
    %53 = arith.xori %52, %38 : tensor<256xi1>
    tt.store %33, %35 mask %53 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
