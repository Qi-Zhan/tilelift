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
  func.func @launch_hecbench_maxpool3d_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hecbench_maxpool3d} {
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
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = tt.get_program_id z : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg3 : i32 to index
    %7 = arith.divsi %arg2, %c2_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = arith.divsi %arg3, %c2_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.index_cast %arg2 : i32 to index
    %12 = arith.muli %2, %c8_i32 : i32
    %13 = arith.muli %4, %c4_i32 : i32
    %14 = tt.make_range 0 to 8 : tensor<8xindex>
    %15 = tt.expand_dims %14, 1 : tensor<8xindex> -> tensor<8x1xindex>
    %16 = tt.expand_dims %15, 2 : tensor<8x1xindex> -> tensor<8x1x1xindex>
    %17 = tt.broadcast %16 : tensor<8x1x1xindex> -> tensor<8x8x4xindex>
    %18 = tt.expand_dims %14, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %19 = tt.expand_dims %18, 2 : tensor<1x8xindex> -> tensor<1x8x1xindex>
    %20 = tt.broadcast %19 : tensor<1x8x1xindex> -> tensor<8x8x4xindex>
    %21 = tt.make_range 0 to 4 : tensor<4xindex>
    %22 = tt.expand_dims %21, 0 : tensor<4xindex> -> tensor<1x4xindex>
    %23 = tt.expand_dims %22, 1 : tensor<1x4xindex> -> tensor<1x1x4xindex>
    %24 = tt.broadcast %23 : tensor<1x1x4xindex> -> tensor<8x8x4xindex>
    %25 = arith.index_cast %20 : tensor<8x8x4xindex> to tensor<8x8x4xi32>
    %26 = tt.splat %12 : i32 -> tensor<8x8x4xi32>
    %27 = arith.addi %26, %25 : tensor<8x8x4xi32>
    %28 = arith.index_cast %24 : tensor<8x8x4xindex> to tensor<8x8x4xi32>
    %29 = tt.splat %13 : i32 -> tensor<8x8x4xi32>
    %30 = arith.addi %29, %28 : tensor<8x8x4xi32>
    %31 = tt.splat %8 : index -> tensor<8x8x4xindex>
    %32 = tt.splat %1 : index -> tensor<8x8x4xindex>
    %33 = tt.mask "(d0)[s0, s1] : (d0 + s1 * 8 - s0 >= 0)"(%17, %31, %32) : (tensor<8x8x4xindex>, tensor<8x8x4xindex>, tensor<8x8x4xindex>) -> tensor<8x8x4xi1>
    %34 = tt.splat %9 : i32 -> tensor<8x8x4xi32>
    %35 = arith.cmpi sge, %27, %34 : tensor<8x8x4xi32>
    %36 = tt.splat %true : i1 -> tensor<8x8x4xi1>
    %37 = arith.select %33, %36, %35 : tensor<8x8x4xi1>, tensor<8x8x4xi1>
    %38 = tt.splat %arg4 : i32 -> tensor<8x8x4xi32>
    %39 = arith.cmpi sge, %30, %38 : tensor<8x8x4xi32>
    %40 = arith.select %37, %36, %39 : tensor<8x8x4xi1>, tensor<8x8x4xi1>
    %41 = arith.xori %40, %36 : tensor<8x8x4xi1>
    %42 = tt.splat %cst : f32 -> tensor<8x8x4xf32>
    %43 = affine.for %arg6 = 0 to 2 iter_args(%arg7 = %42) -> (tensor<8x8x4xf32>) {
      %59 = affine.for %arg8 = 0 to 2 iter_args(%arg9 = %arg7) -> (tensor<8x8x4xf32>) {
        %60 = tt.splat %c2 : index -> tensor<8x8x4xindex>
        %61 = arith.muli %17, %60 : tensor<8x8x4xindex>
        %62 = tt.splat %arg8 : index -> tensor<8x8x4xindex>
        %63 = arith.addi %62, %61 : tensor<8x8x4xindex>
        %64 = arith.muli %1, %c16 : index
        %65 = tt.splat %64 : index -> tensor<8x8x4xindex>
        %66 = arith.addi %63, %65 : tensor<8x8x4xindex>
        %67 = arith.muli %20, %60 : tensor<8x8x4xindex>
        %68 = tt.splat %arg6 : index -> tensor<8x8x4xindex>
        %69 = arith.addi %68, %67 : tensor<8x8x4xindex>
        %70 = arith.muli %3, %c16 : index
        %71 = tt.splat %70 : index -> tensor<8x8x4xindex>
        %72 = arith.addi %69, %71 : tensor<8x8x4xindex>
        %73 = arith.muli %5, %c4 : index
        %74 = tt.splat %73 : index -> tensor<8x8x4xindex>
        %75 = arith.addi %24, %74 : tensor<8x8x4xindex>
        %76 = tt.splat %6 : index -> tensor<8x8x4xindex>
        %77 = arith.muli %75, %76 : tensor<8x8x4xindex>
        %78 = arith.addi %72, %77 : tensor<8x8x4xindex>
        %79 = tt.splat %11 : index -> tensor<8x8x4xindex>
        %80 = arith.muli %78, %79 : tensor<8x8x4xindex>
        %81 = arith.addi %66, %80 : tensor<8x8x4xindex>
        %82 = tt.addptr %arg0, %81 : !tt.ptr<f32>, tensor<8x8x4xindex> -> tensor<8x8x4x!tt.ptr<f32>>
        %83 = tt.load %82 mask %41 : tensor<8x8x4xi1> : tensor<8x8x4x!tt.ptr<f32>> -> tensor<8x8x4xf32>
        %84 = arith.maximumf %arg9, %83 : tensor<8x8x4xf32>
        affine.yield %84 : tensor<8x8x4xf32>
      }
      affine.yield %59 : tensor<8x8x4xf32>
    }
    %44 = arith.muli %1, %c8 : index
    %45 = tt.splat %44 : index -> tensor<8x8x4xindex>
    %46 = arith.addi %17, %45 : tensor<8x8x4xindex>
    %47 = arith.muli %3, %c8 : index
    %48 = tt.splat %47 : index -> tensor<8x8x4xindex>
    %49 = arith.addi %20, %48 : tensor<8x8x4xindex>
    %50 = arith.muli %5, %c4 : index
    %51 = tt.splat %50 : index -> tensor<8x8x4xindex>
    %52 = arith.addi %24, %51 : tensor<8x8x4xindex>
    %53 = tt.splat %10 : index -> tensor<8x8x4xindex>
    %54 = arith.muli %52, %53 : tensor<8x8x4xindex>
    %55 = arith.addi %49, %54 : tensor<8x8x4xindex>
    %56 = arith.muli %55, %31 : tensor<8x8x4xindex>
    %57 = arith.addi %46, %56 : tensor<8x8x4xindex>
    %58 = tt.addptr %arg1, %57 : !tt.ptr<f32>, tensor<8x8x4xindex> -> tensor<8x8x4x!tt.ptr<f32>>
    tt.store %58, %43 mask %41 : tensor<8x8x4xi1> : tensor<8x8x4x!tt.ptr<f32>>, tensor<8x8x4xf32>
    return
  }
}
