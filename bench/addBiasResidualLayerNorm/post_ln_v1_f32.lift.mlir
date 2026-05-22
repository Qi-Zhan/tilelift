module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_add_bias_residual_layernorm_v1_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg5 : i32 to index
    affine.parallel (%arg7) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %5 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      func.call @launch_hecbench_master_add_bias_residual_layernorm_v1_f32_block(%1, %2, %3, %4, %5, %arg5, %arg6) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_add_bias_residual_layernorm_v1_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hecbench_master_add_bias_residual_layernorm_v1_f32} {
    %cst = arith.constant 1.000000e+00 : f32
    %c256_i32 = arith.constant 256 : i32
    %cst_0 = arith.constant 9.99999997E-7 : f32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.cmpi slt, %arg6, %c256_i32 : i32
    %2 = arith.select %1, %arg6, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.sitofp %arg6 : i32 to f32
    %5 = arith.muli %0, %arg6 : i32
    %6 = tt.make_range 0 to 256 : tensor<256xindex>
    %7 = tt.splat %3 : index -> tensor<256xindex>
    %8 = arith.cmpi slt, %6, %7 : tensor<256xindex>
    %9 = arith.index_cast %6 : tensor<256xindex> to tensor<256xi32>
    %10 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
    %11 = tt.splat %cst_1 : f32 -> tensor<256xf32>
    %12 = tt.splat %arg6 : i32 -> tensor<256xi32>
    %13 = arith.cmpi slt, %9, %12 : tensor<256xi32>
    %14 = tt.splat %c1_i32 : i32 -> tensor<256xi32>
    %15 = arith.cmpi slt, %10, %14 : tensor<256xi32>
    %16 = arith.andi %13, %15 : tensor<256xi1>
    %17 = arith.andi %8, %16 : tensor<256xi1>
    %18 = tt.splat %5 : i32 -> tensor<256xi32>
    %19 = arith.addi %18, %9 : tensor<256xi32>
    %20 = arith.index_cast %19 : tensor<256xi32> to tensor<256xindex>
    %21 = tt.addptr %arg0, %20 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %22 = tt.load %21 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %23 = tt.addptr %arg1, %20 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %24 = tt.load %23 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %25 = tt.addptr %arg2, %6 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %26 = tt.load %25 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %27 = arith.addf %22, %24 : tensor<256xf32>
    %28 = arith.addf %27, %26 : tensor<256xf32>
    %29 = arith.addf %11, %28 : tensor<256xf32>
    %30 = arith.select %16, %29, %11 : tensor<256xi1>, tensor<256xf32>
    %31 = tt.reduce %30 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg7: f32, %arg8: f32):
      %52 = arith.addf %arg7, %arg8 : f32
      tt.reduce.return %52 : f32
    } : (tensor<256xf32>) -> f32
    %32 = arith.divf %31, %4 : f32
    %33 = tt.splat %32 : f32 -> tensor<256xf32>
    %34 = arith.subf %28, %33 : tensor<256xf32>
    %35 = arith.mulf %34, %34 : tensor<256xf32>
    %36 = arith.addf %11, %35 : tensor<256xf32>
    %37 = arith.select %16, %36, %11 : tensor<256xi1>, tensor<256xf32>
    %38 = tt.reduce %37 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg7: f32, %arg8: f32):
      %52 = arith.addf %arg7, %arg8 : f32
      tt.reduce.return %52 : f32
    } : (tensor<256xf32>) -> f32
    %39 = arith.divf %38, %4 : f32
    %40 = arith.addf %39, %cst_0 : f32
    %41 = tt.splat %40 : f32 -> tensor<256xf32>
    %42 = math.sqrt %41 : tensor<256xf32>
    %43 = tt.splat %cst : f32 -> tensor<256xf32>
    %44 = arith.divf %43, %42 : tensor<256xf32>
    %45 = arith.mulf %34, %44 : tensor<256xf32>
    %46 = tt.addptr %arg3, %6 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %47 = tt.load %46 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %48 = arith.mulf %45, %47 : tensor<256xf32>
    %49 = tt.addptr %arg4, %6 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %50 = tt.load %49 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %51 = arith.addf %48, %50 : tensor<256xf32>
    tt.store %21, %51 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
