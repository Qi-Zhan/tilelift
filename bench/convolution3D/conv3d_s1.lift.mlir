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
    %cst = arith.constant 0.000000e+00 : f32
    %c16_i32 = arith.constant 16 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = tt.get_program_id z : i32
    %4 = arith.index_cast %arg8 : i32 to index
    %5 = arith.index_cast %arg4 : i32 to index
    %6 = arith.subi %arg7, %arg8 : i32
    %7 = arith.addi %6, %c1_i32 : i32
    %8 = arith.subi %arg6, %arg8 : i32
    %9 = arith.addi %8, %c1_i32 : i32
    %10 = arith.addi %8, %c16_i32 : i32
    %11 = arith.divsi %10, %c16_i32 : i32
    %12 = arith.index_cast %arg6 : i32 to index
    %13 = arith.index_cast %arg7 : i32 to index
    %14 = arith.muli %0, %arg4 : i32
    %15 = arith.muli %14, %arg7 : i32
    %16 = arith.muli %15, %arg6 : i32
    %17 = arith.index_cast %16 : i32 to index
    %18 = arith.muli %0, %arg5 : i32
    %19 = arith.muli %18, %7 : i32
    %20 = arith.muli %19, %9 : i32
    %21 = arith.index_cast %20 : i32 to index
    %22 = arith.muli %1, %7 : i32
    %23 = arith.muli %22, %9 : i32
    %24 = arith.index_cast %23 : i32 to index
    %25 = arith.remui %3, %11 : i32
    %26 = arith.muli %25, %c16_i32 : i32
    %27 = arith.divui %3, %11 : i32
    %28 = arith.muli %27, %c16_i32 : i32
    %29 = arith.addi %21, %24 : index
    %30 = tt.make_range 0 to 16 : tensor<16xindex>
    %31 = tt.expand_dims %30, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %32 = tt.broadcast %31 : tensor<16x1xindex> -> tensor<16x16xindex>
    %33 = tt.expand_dims %30, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %34 = tt.broadcast %33 : tensor<1x16xindex> -> tensor<16x16xindex>
    %35 = arith.index_cast %34 : tensor<16x16xindex> to tensor<16x16xi32>
    %36 = tt.splat %28 : i32 -> tensor<16x16xi32>
    %37 = arith.addi %36, %35 : tensor<16x16xi32>
    %38 = arith.index_cast %37 : tensor<16x16xi32> to tensor<16x16xindex>
    %39 = tt.splat %9 : i32 -> tensor<16x16xi32>
    %40 = arith.muli %37, %39 : tensor<16x16xi32>
    %41 = arith.index_cast %40 : tensor<16x16xi32> to tensor<16x16xindex>
    %42 = arith.index_cast %32 : tensor<16x16xindex> to tensor<16x16xi32>
    %43 = tt.splat %26 : i32 -> tensor<16x16xi32>
    %44 = arith.addi %43, %42 : tensor<16x16xi32>
    %45 = arith.index_cast %44 : tensor<16x16xi32> to tensor<16x16xindex>
    %46 = tt.splat %7 : i32 -> tensor<16x16xi32>
    %47 = arith.cmpi slt, %37, %46 : tensor<16x16xi32>
    %48 = arith.cmpi slt, %44, %39 : tensor<16x16xi32>
    %49 = arith.andi %47, %48 : tensor<16x16xi1>
    %50 = tt.splat %cst : f32 -> tensor<16x16xf32>
    %51 = affine.for %arg9 = 0 to %5 iter_args(%arg10 = %50) -> (tensor<16x16xf32>) {
      %56 = arith.muli %arg9, %13 : index
      %57 = arith.muli %56, %12 : index
      %58 = affine.for %arg11 = 0 to %4 iter_args(%arg12 = %arg10) -> (tensor<16x16xf32>) {
        %59 = tt.splat %arg11 : index -> tensor<16x16xindex>
        %60 = arith.addi %59, %38 : tensor<16x16xindex>
        %61 = tt.splat %12 : index -> tensor<16x16xindex>
        %62 = arith.muli %60, %61 : tensor<16x16xindex>
        %63 = affine.for %arg13 = 0 to %4 iter_args(%arg14 = %arg12) -> (tensor<16x16xf32>) {
          %64 = arith.addi %arg13, %17 : index
          %65 = tt.splat %64 : index -> tensor<16x16xindex>
          %66 = arith.addi %65, %45 : tensor<16x16xindex>
          %67 = tt.splat %57 : index -> tensor<16x16xindex>
          %68 = arith.addi %66, %67 : tensor<16x16xindex>
          %69 = arith.addi %68, %62 : tensor<16x16xindex>
          %70 = tt.addptr %arg0, %69 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
          %71 = tt.load %70 mask %49 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %72 = arith.muli %2, %5 : index
          %73 = arith.muli %72, %4 : index
          %74 = arith.muli %73, %4 : index
          %75 = arith.addi %arg13, %74 : index
          %76 = arith.muli %arg11, %4 : index
          %77 = arith.addi %75, %76 : index
          %78 = arith.muli %arg9, %4 : index
          %79 = arith.muli %78, %4 : index
          %80 = arith.addi %77, %79 : index
          %81 = tt.addptr %arg1, %80 : !tt.ptr<f32>, index -> !tt.ptr<f32>
          %82 = tt.splat %81 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
          %83 = tt.load %82 mask %49 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %84 = arith.mulf %71, %83 : tensor<16x16xf32>
          %85 = arith.addf %arg14, %84 : tensor<16x16xf32>
          affine.yield %85 : tensor<16x16xf32>
        }
        affine.yield %63 : tensor<16x16xf32>
      }
      affine.yield %58 : tensor<16x16xf32>
    }
    %52 = tt.splat %29 : index -> tensor<16x16xindex>
    %53 = arith.addi %52, %41 : tensor<16x16xindex>
    %54 = arith.addi %53, %45 : tensor<16x16xindex>
    %55 = tt.addptr %arg2, %54 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    tt.store %55, %51 mask %49 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    return
  }
}
