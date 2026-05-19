module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_f8cast_ref_e4m3_f32_u8(%arg0: memref<?xi8>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %0 = arith.addi %arg2, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.parallel (%arg3) = (0) to (symbol(%2)) {
      %3 = tt.make_ptr {tile.source_arg = 0 : i32} : <i8>
      %4 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_f8cast_ref_e4m3_f32_u8_block(%3, %4, %arg2) : (!tt.ptr<i8>, !tt.ptr<f32>, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_f8cast_ref_e4m3_f32_u8_block(%arg0: !tt.ptr<i8>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_f8cast_ref_e4m3_f32_u8} {
    %cst = arith.constant 1.638400e+04 : f32
    %c256 = arith.constant 256 : index
    %c-1182793728_i32 = arith.constant -1182793728 : i32
    %c-1006108673_i32 = arith.constant -1006108673 : i32
    %c24_i32 = arith.constant 24 : i32
    %c1_i32 = arith.constant 1 : i32
    %c20_i32 = arith.constant 20 : i32
    %c1015021568_i32 = arith.constant 1015021568 : i32
    %c127_i8 = arith.constant 127 : i8
    %c-2147483648_i32 = arith.constant -2147483648 : i32
    %c1139802112_i32 = arith.constant 1139802112 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg2 : i32 to index
    %3 = tt.make_range 0 to 256 : tensor<256xindex>
    %4 = tt.splat %2 : index -> tensor<256xindex>
    %5 = tt.splat %1 : index -> tensor<256xindex>
    %6 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%3, %4, %5) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %7 = arith.muli %1, %c256 : index
    %8 = tt.splat %7 : index -> tensor<256xindex>
    %9 = arith.addi %3, %8 : tensor<256xindex>
    %10 = tt.addptr %arg1, %9 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %11 = tt.load %10 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %12 = arith.bitcast %11 : tensor<256xf32> to tensor<256xi32>
    %13 = tt.splat %c-2147483648_i32 : i32 -> tensor<256xi32>
    %14 = arith.andi %12, %13 : tensor<256xi32>
    %15 = arith.xori %12, %14 : tensor<256xi32>
    %16 = tt.splat %c1139802112_i32 : i32 -> tensor<256xi32>
    %17 = arith.cmpi sge, %15, %16 : tensor<256xi32>
    %18 = tt.splat %c1015021568_i32 : i32 -> tensor<256xi32>
    %19 = arith.cmpi slt, %15, %18 : tensor<256xi32>
    %20 = arith.bitcast %15 : tensor<256xi32> to tensor<256xf32>
    %21 = tt.splat %cst : f32 -> tensor<256xf32>
    %22 = arith.addf %20, %21 : tensor<256xf32>
    %23 = arith.bitcast %22 : tensor<256xf32> to tensor<256xi32>
    %24 = tt.splat %c-1182793728_i32 : i32 -> tensor<256xi32>
    %25 = arith.addi %23, %24 : tensor<256xi32>
    %26 = arith.trunci %25 : tensor<256xi32> to tensor<256xi8>
    %27 = tt.splat %c20_i32 : i32 -> tensor<256xi32>
    %28 = arith.shrsi %15, %27 : tensor<256xi32>
    %29 = tt.splat %c1_i32 : i32 -> tensor<256xi32>
    %30 = arith.andi %28, %29 : tensor<256xi32>
    %31 = arith.trunci %30 : tensor<256xi32> to tensor<256xi8>
    %32 = tt.splat %c-1006108673_i32 : i32 -> tensor<256xi32>
    %33 = arith.addi %15, %32 : tensor<256xi32>
    %34 = arith.extsi %31 : tensor<256xi8> to tensor<256xi32>
    %35 = arith.addi %33, %34 : tensor<256xi32>
    %36 = arith.shrsi %35, %27 : tensor<256xi32>
    %37 = arith.trunci %36 : tensor<256xi32> to tensor<256xi8>
    %38 = arith.select %19, %26, %37 : tensor<256xi1>, tensor<256xi8>
    %39 = tt.splat %c127_i8 : i8 -> tensor<256xi8>
    %40 = arith.select %17, %39, %38 : tensor<256xi1>, tensor<256xi8>
    %41 = tt.splat %c24_i32 : i32 -> tensor<256xi32>
    %42 = arith.shrui %14, %41 : tensor<256xi32>
    %43 = arith.trunci %42 : tensor<256xi32> to tensor<256xi8>
    %44 = arith.ori %40, %43 : tensor<256xi8>
    %45 = tt.addptr %arg0, %9 : !tt.ptr<i8>, tensor<256xindex> -> tensor<256x!tt.ptr<i8>>
    tt.store %45, %44 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<i8>>, tensor<256xi8>
    return
  }
}
