module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_glu_f32(%arg0: i32, %arg1: i32, %arg2: i32, %arg3: memref<?xf32>, %arg4: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.muli %arg0, %arg1 : i32
    %1 = arith.muli %0, %arg2 : i32
    %2 = arith.addi %1, %c255_i32 : i32
    %3 = arith.divsi %2, %c256_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%4)) {
      %5 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      func.call @launch_hecbench_master_glu_f32_block(%arg0, %arg1, %arg2, %5, %6) : (i32, i32, i32, !tt.ptr<f32>, !tt.ptr<f32>) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_glu_f32_block(%arg0: i32, %arg1: i32, %arg2: i32, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_glu_f32} {
    %c256 = arith.constant 256 : index
    %c256_i32 = arith.constant 256 : i32
    %c0 = arith.constant 0 : index
    %c2_i32 = arith.constant 2 : i32
    %cst = arith.constant 1.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %arg0, %arg1 : i32
    %3 = arith.muli %2, %arg2 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.index_cast %arg2 : i32 to index
    %6 = arith.muli %arg1, %arg2 : i32
    %7 = arith.muli %arg1, %c2_i32 : i32
    %8 = arith.muli %7, %arg2 : i32
    %9 = arith.muli %0, %c256_i32 : i32
    %10 = tt.make_range 0 to 256 : tensor<256xindex>
    %11 = arith.index_cast %10 : tensor<256xindex> to tensor<256xi32>
    %12 = tt.splat %9 : i32 -> tensor<256xi32>
    %13 = arith.addi %12, %11 : tensor<256xi32>
    %14 = arith.index_cast %13 : tensor<256xi32> to tensor<256xindex>
    %15 = tt.splat %5 : index -> tensor<256xindex>
    %16 = arith.remsi %14, %15 : tensor<256xindex>
    %17 = arith.addi %16, %15 : tensor<256xindex>
    %18 = tt.splat %c0 : index -> tensor<256xindex>
    %19 = arith.cmpi slt, %16, %18 : tensor<256xindex>
    %20 = arith.select %19, %17, %16 : tensor<256xi1>, tensor<256xindex>
    %21 = tt.splat %arg2 : i32 -> tensor<256xi32>
    %22 = arith.divsi %13, %21 : tensor<256xi32>
    %23 = tt.splat %arg1 : i32 -> tensor<256xi32>
    %24 = arith.remsi %22, %23 : tensor<256xi32>
    %25 = arith.muli %24, %21 : tensor<256xi32>
    %26 = arith.index_cast %25 : tensor<256xi32> to tensor<256xindex>
    %27 = arith.addi %24, %23 : tensor<256xi32>
    %28 = arith.muli %27, %21 : tensor<256xi32>
    %29 = arith.index_cast %28 : tensor<256xi32> to tensor<256xindex>
    %30 = arith.divsi %13, %23 : tensor<256xi32>
    %31 = arith.divsi %30, %21 : tensor<256xi32>
    %32 = tt.splat %8 : i32 -> tensor<256xi32>
    %33 = arith.muli %31, %32 : tensor<256xi32>
    %34 = arith.index_cast %33 : tensor<256xi32> to tensor<256xindex>
    %35 = tt.splat %6 : i32 -> tensor<256xi32>
    %36 = arith.muli %31, %35 : tensor<256xi32>
    %37 = arith.index_cast %36 : tensor<256xi32> to tensor<256xindex>
    %38 = arith.muli %1, %c256 : index
    %39 = tt.splat %38 : index -> tensor<256xindex>
    %40 = arith.addi %10, %39 : tensor<256xindex>
    %41 = tt.splat %4 : index -> tensor<256xindex>
    %42 = arith.cmpi slt, %40, %41 : tensor<256xindex>
    %43 = arith.addi %34, %26 : tensor<256xindex>
    %44 = arith.addi %43, %20 : tensor<256xindex>
    %45 = tt.addptr %arg3, %44 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %46 = tt.load %45 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %47 = arith.addi %34, %29 : tensor<256xindex>
    %48 = arith.addi %47, %20 : tensor<256xindex>
    %49 = tt.addptr %arg3, %48 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %50 = tt.load %49 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %51 = arith.negf %50 : tensor<256xf32>
    %52 = math.exp %51 : tensor<256xf32>
    %53 = tt.splat %cst : f32 -> tensor<256xf32>
    %54 = arith.addf %52, %53 : tensor<256xf32>
    %55 = arith.divf %53, %54 : tensor<256xf32>
    %56 = arith.mulf %46, %55 : tensor<256xf32>
    %57 = arith.addi %37, %26 : tensor<256xindex>
    %58 = arith.addi %57, %20 : tensor<256xindex>
    %59 = tt.addptr %arg4, %58 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    tt.store %59, %56 mask %42 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
