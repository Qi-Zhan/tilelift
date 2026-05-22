module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_softmax_online2_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c32_i32 = arith.constant 32 : i32
    %c255_i32 = arith.constant 255 : i32
    %0 = arith.muli %arg2, %c32_i32 : i32
    %1 = arith.addi %0, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%3)) {
      %4 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %5 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_softmax_online2_f32_block(%4, %5, %arg2, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_softmax_online2_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_softmax_online2_f32} {
    %cst = arith.constant 0xFF800000 : f32
    %c1 = arith.constant 1 : index
    %c31 = arith.constant 31 : index
    %c0 = arith.constant 0 : index
    %c-8 = arith.constant -8 : index
    %c-1 = arith.constant -1 : index
    %c8_i32 = arith.constant 8 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c32 = arith.constant 32 : index
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg2 : i32 to index
    %3 = arith.index_cast %arg3 : i32 to index
    %4 = arith.muli %0, %c8_i32 : i32
    %5 = tt.make_range 0 to 256 : tensor<256xindex>
    %6 = tt.splat %c32 : index -> tensor<256xindex>
    %7 = arith.remsi %5, %6 : tensor<256xindex>
    %8 = arith.index_cast %5 : tensor<256xindex> to tensor<256xi32>
    %9 = tt.splat %c32_i32 : i32 -> tensor<256xi32>
    %10 = arith.divsi %8, %9 : tensor<256xi32>
    %11 = tt.splat %4 : i32 -> tensor<256xi32>
    %12 = arith.addi %11, %10 : tensor<256xi32>
    %13 = tt.splat %arg3 : i32 -> tensor<256xi32>
    %14 = arith.muli %12, %13 : tensor<256xi32>
    %15 = arith.index_cast %14 : tensor<256xi32> to tensor<256xindex>
    %16 = tt.splat %3 : index -> tensor<256xindex>
    %17 = arith.cmpi slt, %5, %16 : tensor<256xindex>
    %18 = arith.divsi %5, %6 : tensor<256xindex>
    %19 = tt.splat %c-1 : index -> tensor<256xindex>
    %20 = arith.muli %18, %19 : tensor<256xindex>
    %21 = arith.muli %1, %c-8 : index
    %22 = arith.addi %21, %2 : index
    %23 = tt.splat %22 : index -> tensor<256xindex>
    %24 = arith.addi %20, %23 : tensor<256xindex>
    %25 = arith.addi %24, %19 : tensor<256xindex>
    %26 = tt.splat %c0 : index -> tensor<256xindex>
    %27 = arith.cmpi sge, %25, %26 : tensor<256xindex>
    %28 = arith.andi %17, %27 : tensor<256xi1>
    %29 = tt.splat %cst_0 : f32 -> tensor<256xf32>
    %30 = tt.splat %cst : f32 -> tensor<256xf32>
    %31 = arith.cmpi slt, %3, %c0 : index
    %32 = arith.select %31, %c0, %3 : index
    %33 = arith.addi %32, %c31 : index
    %34 = arith.divsi %33, %c32 : index
    %35:2 = scf.for %arg4 = %c0 to %34 step %c1 iter_args(%arg5 = %29, %arg6 = %30) -> (tensor<256xf32>, tensor<256xf32>) {
      %39 = arith.muli %arg4, %c32 : index
      %40 = tt.splat %39 : index -> tensor<256xindex>
      %41 = arith.addi %7, %40 : tensor<256xindex>
      %42 = arith.cmpi slt, %41, %16 : tensor<256xindex>
      %43 = arith.andi %28, %42 : tensor<256xi1>
      %44 = arith.addi %41, %15 : tensor<256xindex>
      %45 = tt.addptr %arg1, %44 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %46 = tt.load %45 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %47 = arith.maximumf %arg6, %46 : tensor<256xf32>
      %48 = arith.subf %arg6, %47 : tensor<256xf32>
      %49 = math.exp %48 : tensor<256xf32>
      %50 = arith.mulf %arg5, %49 : tensor<256xf32>
      %51 = arith.subf %46, %47 : tensor<256xf32>
      %52 = math.exp %51 : tensor<256xf32>
      %53 = arith.addf %50, %52 : tensor<256xf32>
      %54 = arith.select %43, %53, %arg5 : tensor<256xi1>, tensor<256xf32>
      %55 = arith.select %43, %47, %arg6 : tensor<256xi1>, tensor<256xf32>
      scf.yield %54, %55 : tensor<256xf32>, tensor<256xf32>
    }
    %36:2 = tt.reduce %35#0, %35#1 axis = 0 attributes {mode = "down", tilelift.reduce.scope = "warp"} {
    ^bb0(%arg4: f32, %arg5: f32, %arg6: f32, %arg7: f32):
      %39 = arith.cmpf ogt, %arg7, %arg5 : f32
      %40 = arith.select %39, %arg7, %arg5 : f32
      %41:2 = scf.if %39 -> (f32, f32) {
        %43 = arith.subf %arg5, %arg7 : f32
        %44 = math.exp %43 : f32
        %45 = arith.mulf %arg4, %44 : f32
        scf.yield %arg6, %45 : f32, f32
      } else {
        %43 = arith.subf %arg7, %arg5 : f32
        %44 = math.exp %43 : f32
        %45 = arith.mulf %arg6, %44 : f32
        scf.yield %45, %arg4 : f32, f32
      }
      %42 = arith.addf %41#1, %41#0 : f32
      tt.reduce.return %42, %40 : f32, f32
    } : (tensor<256xf32>, tensor<256xf32>) -> (f32, f32)
    %37 = tt.splat %36#0 : f32 -> tensor<256xf32>
    %38 = tt.splat %36#1 : f32 -> tensor<256xf32>
    scf.for %arg4 = %c0 to %34 step %c1 {
      %39 = arith.muli %arg4, %c32 : index
      %40 = tt.splat %39 : index -> tensor<256xindex>
      %41 = arith.addi %7, %40 : tensor<256xindex>
      %42 = arith.cmpi slt, %41, %16 : tensor<256xindex>
      %43 = arith.andi %28, %42 : tensor<256xi1>
      %44 = arith.addi %41, %15 : tensor<256xindex>
      %45 = tt.addptr %arg1, %44 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %46 = tt.load %45 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %47 = arith.subf %46, %38 : tensor<256xf32>
      %48 = math.exp %47 : tensor<256xf32>
      %49 = arith.divf %48, %37 : tensor<256xf32>
      %50 = tt.addptr %arg0, %44 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      tt.store %50, %49 mask %43 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
