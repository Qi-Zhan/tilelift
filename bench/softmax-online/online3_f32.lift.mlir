module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_softmax_online3_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg2 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_softmax_online3_f32_block(%1, %2, %arg2, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_softmax_online3_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_softmax_online3_f32} {
    %cst = arith.constant 0xFF800000 : f32
    %c-1 = arith.constant -1 : index
    %c255 = arith.constant 255 : index
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i32 to index
    %3 = tt.make_range 0 to 256 : tensor<256xindex>
    %4 = arith.cmpi slt, %2, %c0 : index
    %5 = arith.select %4, %c0, %2 : index
    %6 = arith.addi %5, %c255 : index
    %7 = arith.divsi %6, %c256 : index
    %8 = tt.splat %cst_0 : f32 -> tensor<256xf32>
    %9 = tt.splat %cst : f32 -> tensor<256xf32>
    %10:2 = scf.for %arg4 = %c0 to %7 step %c1 iter_args(%arg5 = %8, %arg6 = %9) -> (tensor<256xf32>, tensor<256xf32>) {
      %17 = arith.muli %arg4, %c256 : index
      %18 = tt.splat %17 : index -> tensor<256xindex>
      %19 = arith.addi %3, %18 : tensor<256xindex>
      %20 = tt.splat %2 : index -> tensor<256xindex>
      %21 = arith.cmpi slt, %19, %20 : tensor<256xindex>
      %22 = arith.muli %1, %2 : index
      %23 = tt.splat %22 : index -> tensor<256xindex>
      %24 = arith.addi %3, %23 : tensor<256xindex>
      %25 = tt.splat %c-1 : index -> tensor<256xindex>
      %26 = arith.muli %3, %25 : tensor<256xindex>
      %27 = arith.addi %26, %19 : tensor<256xindex>
      %28 = tt.splat %c256 : index -> tensor<256xindex>
      %29 = arith.divsi %27, %28 : tensor<256xindex>
      %30 = arith.muli %29, %28 : tensor<256xindex>
      %31 = arith.addi %24, %30 : tensor<256xindex>
      %32 = tt.addptr %arg1, %31 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %33 = tt.load %32 mask %21 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %34 = arith.cmpf ogt, %33, %arg6 : tensor<256xf32>
      %35 = arith.select %34, %33, %arg6 : tensor<256xi1>, tensor<256xf32>
      %36 = arith.subf %arg6, %33 : tensor<256xf32>
      %37 = math.exp %36 : tensor<256xf32>
      %38 = arith.mulf %arg5, %37 : tensor<256xf32>
      %39 = arith.select %34, %38, %arg5 : tensor<256xi1>, tensor<256xf32>
      %40 = arith.subf %33, %35 : tensor<256xf32>
      %41 = math.exp %40 : tensor<256xf32>
      %42 = arith.addf %39, %41 : tensor<256xf32>
      %43 = arith.select %21, %42, %arg5 : tensor<256xi1>, tensor<256xf32>
      %44 = arith.select %21, %35, %arg6 : tensor<256xi1>, tensor<256xf32>
      scf.yield %43, %44 : tensor<256xf32>, tensor<256xf32>
    }
    %11 = tt.reduce %10#1 axis = 0 attributes {tilelift.reduce.scope = "block"} {
    ^bb0(%arg4: f32, %arg5: f32):
      %17 = arith.maximumf %arg4, %arg5 : f32
      tt.reduce.return %17 : f32
    } : (tensor<256xf32>) -> f32
    %12 = tt.splat %11 : f32 -> tensor<256xf32>
    %13 = arith.subf %10#1, %12 : tensor<256xf32>
    %14 = math.exp %13 : tensor<256xf32>
    %15 = arith.mulf %10#0, %14 : tensor<256xf32>
    %16 = tt.reduce %15 axis = 0 attributes {tilelift.reduce.scope = "block"} {
    ^bb0(%arg4: f32, %arg5: f32):
      %17 = arith.addf %arg4, %arg5 : f32
      tt.reduce.return %17 : f32
    } : (tensor<256xf32>) -> f32
    scf.for %arg4 = %c0 to %7 step %c1 {
      %17 = arith.muli %arg4, %c256 : index
      %18 = tt.splat %17 : index -> tensor<256xindex>
      %19 = arith.addi %3, %18 : tensor<256xindex>
      %20 = tt.splat %2 : index -> tensor<256xindex>
      %21 = arith.cmpi slt, %19, %20 : tensor<256xindex>
      %22 = arith.muli %1, %2 : index
      %23 = tt.splat %22 : index -> tensor<256xindex>
      %24 = arith.addi %3, %23 : tensor<256xindex>
      %25 = tt.splat %c-1 : index -> tensor<256xindex>
      %26 = arith.muli %3, %25 : tensor<256xindex>
      %27 = arith.addi %26, %19 : tensor<256xindex>
      %28 = tt.splat %c256 : index -> tensor<256xindex>
      %29 = arith.divsi %27, %28 : tensor<256xindex>
      %30 = arith.muli %29, %28 : tensor<256xindex>
      %31 = arith.addi %24, %30 : tensor<256xindex>
      %32 = tt.addptr %arg1, %31 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %33 = tt.load %32 mask %21 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %34 = arith.subf %33, %12 : tensor<256xf32>
      %35 = math.exp %34 : tensor<256xf32>
      %36 = tt.splat %16 : f32 -> tensor<256xf32>
      %37 = arith.divf %35, %36 : tensor<256xf32>
      %38 = tt.addptr %arg0, %31 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      tt.store %38, %37 mask %21 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
