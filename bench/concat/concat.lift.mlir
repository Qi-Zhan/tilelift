module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_concat_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.muli %arg3, %arg4 : i32
    %1 = arith.addi %arg5, %arg6 : i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.addi %2, %c255_i32 : i32
    %4 = arith.divsi %3, %c256_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    affine.parallel (%arg7) = (0) to (symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_concat_f32_block(%6, %7, %8, %arg3, %arg4, %arg5, %arg6) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_concat_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_concat_f32} {
    %c256 = arith.constant 256 : index
    %true = arith.constant true
    %c256_i32 = arith.constant 256 : i32
    %c0 = arith.constant 0 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %arg3, %arg4 : i32
    %3 = arith.addi %arg5, %arg6 : i32
    %4 = arith.muli %2, %3 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg4 : i32 to index
    %7 = arith.muli %0, %c256_i32 : i32
    %8 = tt.make_range 0 to 256 : tensor<256xindex>
    %9 = arith.index_cast %8 : tensor<256xindex> to tensor<256xi32>
    %10 = tt.splat %7 : i32 -> tensor<256xi32>
    %11 = arith.addi %10, %9 : tensor<256xi32>
    %12 = arith.index_cast %11 : tensor<256xi32> to tensor<256xindex>
    %13 = tt.splat %arg4 : i32 -> tensor<256xi32>
    %14 = arith.divsi %11, %13 : tensor<256xi32>
    %15 = tt.splat %3 : i32 -> tensor<256xi32>
    %16 = arith.remsi %14, %15 : tensor<256xi32>
    %17 = tt.splat %arg5 : i32 -> tensor<256xi32>
    %18 = arith.cmpi slt, %16, %17 : tensor<256xi32>
    %19 = arith.subi %16, %17 : tensor<256xi32>
    %20 = arith.select %18, %16, %19 : tensor<256xi1>, tensor<256xi32>
    %21 = arith.muli %20, %13 : tensor<256xi32>
    %22 = arith.index_cast %21 : tensor<256xi32> to tensor<256xindex>
    %23 = tt.splat %arg6 : i32 -> tensor<256xi32>
    %24 = arith.select %18, %17, %23 : tensor<256xi1>, tensor<256xi32>
    %25 = arith.divsi %14, %15 : tensor<256xi32>
    %26 = arith.muli %25, %24 : tensor<256xi32>
    %27 = arith.muli %26, %13 : tensor<256xi32>
    %28 = arith.index_cast %27 : tensor<256xi32> to tensor<256xindex>
    %29 = tt.splat %5 : index -> tensor<256xindex>
    %30 = tt.splat %1 : index -> tensor<256xindex>
    %31 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%8, %29, %30) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %32 = arith.andi %31, %18 : tensor<256xi1>
    %33 = arith.addi %28, %22 : tensor<256xindex>
    %34 = tt.splat %6 : index -> tensor<256xindex>
    %35 = arith.remsi %12, %34 : tensor<256xindex>
    %36 = tt.splat %c0 : index -> tensor<256xindex>
    %37 = arith.cmpi slt, %35, %36 : tensor<256xindex>
    %38 = arith.addi %35, %34 : tensor<256xindex>
    %39 = arith.select %37, %38, %35 : tensor<256xi1>, tensor<256xindex>
    %40 = arith.addi %33, %39 : tensor<256xindex>
    %41 = tt.addptr %arg0, %40 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %42 = tt.load %41 mask %32 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %43 = tt.splat %true : i1 -> tensor<256xi1>
    %44 = arith.xori %18, %43 : tensor<256xi1>
    %45 = arith.andi %31, %44 : tensor<256xi1>
    %46 = tt.addptr %arg1, %40 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %47 = tt.load %46 mask %45 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %48 = arith.select %18, %42, %47 : tensor<256xi1>, tensor<256xf32>
    %49 = arith.muli %1, %c256 : index
    %50 = tt.splat %49 : index -> tensor<256xindex>
    %51 = arith.addi %8, %50 : tensor<256xindex>
    %52 = tt.addptr %arg2, %51 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    tt.store %52, %48 mask %31 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
