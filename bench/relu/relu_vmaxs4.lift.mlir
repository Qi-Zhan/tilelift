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
    %4 = arith.muli %1, %c256 : index
    %5 = tt.splat %4 : index -> tensor<256xindex>
    %6 = arith.addi %3, %5 : tensor<256xindex>
    %7 = tt.splat %2 : index -> tensor<256xindex>
    %8 = arith.cmpi slt, %6, %7 : tensor<256xindex>
    %9 = tt.addptr %arg1, %6 : !tt.ptr<i32>, tensor<256xindex> -> tensor<256x!tt.ptr<i32>>
    %10 = tt.load %9 mask %8 : tensor<256xi1> : tensor<256x!tt.ptr<i32>> -> tensor<256xi32>
    %11 = tt.splat %c255_i32 : i32 -> tensor<256xi32>
    %12 = arith.andi %10, %11 : tensor<256xi32>
    %13 = tt.splat %c128_i32 : i32 -> tensor<256xi32>
    %14 = arith.cmpi sge, %12, %13 : tensor<256xi32>
    %15 = tt.splat %c-256_i32 : i32 -> tensor<256xi32>
    %16 = arith.addi %12, %15 : tensor<256xi32>
    %17 = arith.select %14, %16, %12 : tensor<256xi1>, tensor<256xi32>
    %18 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
    %19 = arith.cmpi sgt, %17, %18 : tensor<256xi32>
    %20 = arith.select %19, %17, %18 : tensor<256xi1>, tensor<256xi32>
    %21 = arith.andi %20, %11 : tensor<256xi32>
    %22 = tt.splat %c8_i32 : i32 -> tensor<256xi32>
    %23 = arith.shrsi %10, %22 : tensor<256xi32>
    %24 = arith.andi %23, %11 : tensor<256xi32>
    %25 = arith.cmpi sge, %24, %13 : tensor<256xi32>
    %26 = arith.addi %24, %15 : tensor<256xi32>
    %27 = arith.select %25, %26, %24 : tensor<256xi1>, tensor<256xi32>
    %28 = arith.cmpi sgt, %27, %18 : tensor<256xi32>
    %29 = arith.select %28, %27, %18 : tensor<256xi1>, tensor<256xi32>
    %30 = arith.andi %29, %11 : tensor<256xi32>
    %31 = arith.shli %30, %22 : tensor<256xi32>
    %32 = arith.ori %21, %31 : tensor<256xi32>
    %33 = tt.splat %c16_i32 : i32 -> tensor<256xi32>
    %34 = arith.shrsi %10, %33 : tensor<256xi32>
    %35 = arith.andi %34, %11 : tensor<256xi32>
    %36 = arith.cmpi sge, %35, %13 : tensor<256xi32>
    %37 = arith.addi %35, %15 : tensor<256xi32>
    %38 = arith.select %36, %37, %35 : tensor<256xi1>, tensor<256xi32>
    %39 = arith.cmpi sgt, %38, %18 : tensor<256xi32>
    %40 = arith.select %39, %38, %18 : tensor<256xi1>, tensor<256xi32>
    %41 = arith.andi %40, %11 : tensor<256xi32>
    %42 = arith.shli %41, %33 : tensor<256xi32>
    %43 = arith.ori %32, %42 : tensor<256xi32>
    %44 = tt.splat %c24_i32 : i32 -> tensor<256xi32>
    %45 = arith.shrsi %10, %44 : tensor<256xi32>
    %46 = arith.andi %45, %11 : tensor<256xi32>
    %47 = arith.cmpi sge, %46, %13 : tensor<256xi32>
    %48 = arith.addi %46, %15 : tensor<256xi32>
    %49 = arith.select %47, %48, %46 : tensor<256xi1>, tensor<256xi32>
    %50 = arith.cmpi sgt, %49, %18 : tensor<256xi32>
    %51 = arith.select %50, %49, %18 : tensor<256xi1>, tensor<256xi32>
    %52 = arith.andi %51, %11 : tensor<256xi32>
    %53 = arith.shli %52, %44 : tensor<256xi32>
    %54 = arith.ori %43, %53 : tensor<256xi32>
    %55 = tt.addptr %arg2, %6 : !tt.ptr<i32>, tensor<256xindex> -> tensor<256x!tt.ptr<i32>>
    tt.store %55, %54 mask %8 : tensor<256xi1> : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    return
  }
}
