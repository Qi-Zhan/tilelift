module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution3d_s1_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c16_i32 = arith.constant 16 : i32
    %0 = arith.subi %arg7, %arg8 : i32
    %1 = arith.subi %arg6, %arg8 : i32
    %2 = arith.addi %1, %c16_i32 : i32
    %3 = arith.divsi %2, %c16_i32 : i32
    %4 = arith.addi %0, %c16_i32 : i32
    %5 = arith.divsi %4, %c16_i32 : i32
    %6 = arith.muli %5, %3 : i32
    %7 = arith.index_cast %arg3 : i32 to index
    %8 = arith.index_cast %arg5 : i32 to index
    %9 = arith.index_cast %6 : i32 to index
    affine.parallel (%arg9, %arg10, %arg11) = (0, 0, 0) to (symbol(%7), symbol(%8), symbol(%9)) {
      %10 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %11 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %12 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_convolution3d_s1_f32_block(%10, %11, %12, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_convolution3d_s1_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 16, 16>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_convolution3d_s1_f32} {
    %c15 = arith.constant 15 : index
    %c4 = arith.constant 4 : index
    %cst = arith.constant 0.000000e+00 : f32
    %c16_i32 = arith.constant 16 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = tt.get_program_id z : i32
    %3 = arith.index_cast %arg8 : i32 to index
    %4 = arith.index_cast %arg4 : i32 to index
    %5 = arith.muli %0, %arg5 : i32
    %6 = arith.subi %arg7, %arg8 : i32
    %7 = arith.addi %6, %c1_i32 : i32
    %8 = arith.muli %5, %7 : i32
    %9 = arith.subi %arg6, %arg8 : i32
    %10 = arith.addi %9, %c1_i32 : i32
    %11 = arith.muli %8, %10 : i32
    %12 = arith.index_cast %11 : i32 to index
    %13 = arith.muli %1, %7 : i32
    %14 = arith.muli %13, %10 : i32
    %15 = arith.index_cast %14 : i32 to index
    %16 = arith.addi %12, %15 : index
    %17 = tt.splat %16 : index -> tensor<256xindex>
    %18 = arith.addi %9, %c16_i32 : i32
    %19 = arith.divsi %18, %c16_i32 : i32
    %20 = arith.divui %2, %19 : i32
    %21 = arith.muli %20, %c16_i32 : i32
    %22 = tt.splat %21 : i32 -> tensor<256xi32>
    %23 = tt.make_range 0 to 256 : tensor<256xindex>
    %24 = tt.splat %c4 : index -> tensor<256xindex>
    %25 = arith.shrui %23, %24 : tensor<256xindex>
    %26 = arith.index_cast %25 : tensor<256xindex> to tensor<256xi32>
    %27 = arith.addi %22, %26 : tensor<256xi32>
    %28 = tt.splat %10 : i32 -> tensor<256xi32>
    %29 = arith.muli %27, %28 : tensor<256xi32>
    %30 = arith.index_cast %29 : tensor<256xi32> to tensor<256xindex>
    %31 = arith.addi %17, %30 : tensor<256xindex>
    %32 = arith.remui %2, %19 : i32
    %33 = arith.muli %32, %c16_i32 : i32
    %34 = tt.splat %33 : i32 -> tensor<256xi32>
    %35 = tt.splat %c15 : index -> tensor<256xindex>
    %36 = arith.andi %23, %35 : tensor<256xindex>
    %37 = arith.index_cast %36 : tensor<256xindex> to tensor<256xi32>
    %38 = arith.addi %34, %37 : tensor<256xi32>
    %39 = arith.index_cast %38 : tensor<256xi32> to tensor<256xindex>
    %40 = arith.addi %31, %39 : tensor<256xindex>
    %41 = tt.addptr %arg2, %40 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %42 = tt.splat %cst : f32 -> tensor<256xf32>
    %43 = affine.for %arg9 = 0 to %4 iter_args(%arg10 = %42) -> (tensor<256xf32>) {
      %48 = affine.for %arg11 = 0 to %3 iter_args(%arg12 = %arg10) -> (tensor<256xf32>) {
        %49 = affine.for %arg13 = 0 to %3 iter_args(%arg14 = %arg12) -> (tensor<256xf32>) {
          %50 = arith.muli %0, %arg4 : i32
          %51 = arith.muli %50, %arg7 : i32
          %52 = arith.muli %51, %arg6 : i32
          %53 = arith.index_cast %52 : i32 to index
          %54 = arith.addi %arg13, %53 : index
          %55 = tt.splat %54 : index -> tensor<256xindex>
          %56 = arith.addi %55, %39 : tensor<256xindex>
          %57 = arith.index_cast %arg7 : i32 to index
          %58 = arith.muli %arg9, %57 : index
          %59 = arith.index_cast %arg6 : i32 to index
          %60 = arith.muli %58, %59 : index
          %61 = tt.splat %60 : index -> tensor<256xindex>
          %62 = arith.addi %56, %61 : tensor<256xindex>
          %63 = tt.splat %arg11 : index -> tensor<256xindex>
          %64 = arith.index_cast %27 : tensor<256xi32> to tensor<256xindex>
          %65 = arith.addi %63, %64 : tensor<256xindex>
          %66 = tt.splat %59 : index -> tensor<256xindex>
          %67 = arith.muli %65, %66 : tensor<256xindex>
          %68 = arith.addi %62, %67 : tensor<256xindex>
          %69 = tt.addptr %arg0, %68 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
          %70 = tt.splat %7 : i32 -> tensor<256xi32>
          %71 = arith.cmpi slt, %27, %70 : tensor<256xi32>
          %72 = arith.cmpi slt, %38, %28 : tensor<256xi32>
          %73 = arith.andi %71, %72 : tensor<256xi1>
          %74 = tt.load %69 mask %73 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
          %75 = arith.index_cast %1 : i32 to index
          %76 = arith.muli %75, %4 : index
          %77 = arith.muli %76, %3 : index
          %78 = arith.muli %77, %3 : index
          %79 = arith.addi %arg13, %78 : index
          %80 = arith.muli %arg11, %3 : index
          %81 = arith.addi %79, %80 : index
          %82 = arith.muli %arg9, %3 : index
          %83 = arith.muli %82, %3 : index
          %84 = arith.addi %81, %83 : index
          %85 = tt.addptr %arg1, %84 : !tt.ptr<f32>, index -> !tt.ptr<f32>
          %86 = tt.splat %85 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
          %87 = tt.load %86 mask %73 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
          %88 = arith.mulf %74, %87 : tensor<256xf32>
          %89 = arith.addf %arg14, %88 : tensor<256xf32>
          affine.yield %89 : tensor<256xf32>
        }
        affine.yield %49 : tensor<256xf32>
      }
      affine.yield %48 : tensor<256xf32>
    }
    %44 = tt.splat %7 : i32 -> tensor<256xi32>
    %45 = arith.cmpi slt, %27, %44 : tensor<256xi32>
    %46 = arith.cmpi slt, %38, %28 : tensor<256xi32>
    %47 = arith.andi %45, %46 : tensor<256xi1>
    tt.store %41, %43 mask %47 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
