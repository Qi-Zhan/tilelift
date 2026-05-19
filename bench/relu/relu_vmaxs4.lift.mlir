module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_relu_vmaxs4(%arg0: i32, %arg1: memref<?xi32>, %arg2: memref<?xi32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %0 = arith.addi %arg0, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.parallel (%arg3) = (0) to (symbol(%2)) {
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <i32>
      %4 = tt.make_ptr {tile.source_arg = 2 : i32} : <i32>
      func.call @launch_hecbench_master_relu_vmaxs4_block(%arg0, %3, %4) : (i32, !tt.ptr<i32>, !tt.ptr<i32>) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_relu_vmaxs4_block(%arg0: i32, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<i32>) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_relu_vmaxs4} {
    %c256 = arith.constant 256 : index
    %c24_i32 = arith.constant 24 : i32
    %c16_i32 = arith.constant 16 : i32
    %c8_i32 = arith.constant 8 : i32
    %c0_i32 = arith.constant 0 : i32
    %c-256_i32 = arith.constant -256 : i32
    %c128_i32 = arith.constant 128 : i32
    %c255_i32 = arith.constant 255 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg0 : i32 to index
    %3 = tt.make_range 0 to 256 : tensor<256xindex>
    %4 = tt.splat %2 : index -> tensor<256xindex>
    %5 = tt.splat %1 : index -> tensor<256xindex>
    %6 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%3, %4, %5) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %7 = arith.muli %1, %c256 : index
    %8 = tt.splat %7 : index -> tensor<256xindex>
    %9 = arith.addi %3, %8 : tensor<256xindex>
    %10 = tt.addptr %arg1, %9 : !tt.ptr<i32>, tensor<256xindex> -> tensor<256x!tt.ptr<i32>>
    %11 = tt.load %10 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<i32>> -> tensor<256xi32>
    %12 = tt.splat %c255_i32 : i32 -> tensor<256xi32>
    %13 = arith.andi %11, %12 : tensor<256xi32>
    %14 = tt.splat %c128_i32 : i32 -> tensor<256xi32>
    %15 = arith.cmpi sge, %13, %14 : tensor<256xi32>
    %16 = tt.splat %c-256_i32 : i32 -> tensor<256xi32>
    %17 = arith.addi %13, %16 : tensor<256xi32>
    %18 = arith.select %15, %17, %13 : tensor<256xi1>, tensor<256xi32>
    %19 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
    %20 = arith.cmpi sgt, %18, %19 : tensor<256xi32>
    %21 = arith.select %20, %18, %19 : tensor<256xi1>, tensor<256xi32>
    %22 = arith.andi %21, %12 : tensor<256xi32>
    %23 = tt.splat %c8_i32 : i32 -> tensor<256xi32>
    %24 = arith.shrsi %11, %23 : tensor<256xi32>
    %25 = arith.andi %24, %12 : tensor<256xi32>
    %26 = arith.cmpi sge, %25, %14 : tensor<256xi32>
    %27 = arith.addi %25, %16 : tensor<256xi32>
    %28 = arith.select %26, %27, %25 : tensor<256xi1>, tensor<256xi32>
    %29 = arith.cmpi sgt, %28, %19 : tensor<256xi32>
    %30 = arith.select %29, %28, %19 : tensor<256xi1>, tensor<256xi32>
    %31 = arith.andi %30, %12 : tensor<256xi32>
    %32 = arith.shli %31, %23 : tensor<256xi32>
    %33 = arith.ori %22, %32 : tensor<256xi32>
    %34 = tt.splat %c16_i32 : i32 -> tensor<256xi32>
    %35 = arith.shrsi %11, %34 : tensor<256xi32>
    %36 = arith.andi %35, %12 : tensor<256xi32>
    %37 = arith.cmpi sge, %36, %14 : tensor<256xi32>
    %38 = arith.addi %36, %16 : tensor<256xi32>
    %39 = arith.select %37, %38, %36 : tensor<256xi1>, tensor<256xi32>
    %40 = arith.cmpi sgt, %39, %19 : tensor<256xi32>
    %41 = arith.select %40, %39, %19 : tensor<256xi1>, tensor<256xi32>
    %42 = arith.andi %41, %12 : tensor<256xi32>
    %43 = arith.shli %42, %34 : tensor<256xi32>
    %44 = arith.ori %33, %43 : tensor<256xi32>
    %45 = tt.splat %c24_i32 : i32 -> tensor<256xi32>
    %46 = arith.shrsi %11, %45 : tensor<256xi32>
    %47 = arith.andi %46, %12 : tensor<256xi32>
    %48 = arith.cmpi sge, %47, %14 : tensor<256xi32>
    %49 = arith.addi %47, %16 : tensor<256xi32>
    %50 = arith.select %48, %49, %47 : tensor<256xi1>, tensor<256xi32>
    %51 = arith.cmpi sgt, %50, %19 : tensor<256xi32>
    %52 = arith.select %51, %50, %19 : tensor<256xi1>, tensor<256xi32>
    %53 = arith.andi %52, %12 : tensor<256xi32>
    %54 = arith.shli %53, %45 : tensor<256xi32>
    %55 = arith.ori %44, %54 : tensor<256xi32>
    %56 = tt.addptr %arg2, %9 : !tt.ptr<i32>, tensor<256xindex> -> tensor<256x!tt.ptr<i32>>
    tt.store %56, %55 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    return
  }
}
