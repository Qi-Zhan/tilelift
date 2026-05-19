module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_scatter_sum_f32_flat(%arg0: memref<?xf32>, %arg1: memref<?xi64>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %0 = arith.addi %arg6, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.parallel (%arg7) = (0) to (symbol(%2)) {
      %3 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 1 : i32} : <i64>
      %5 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_scatter_sum_f32_flat_block(%3, %4, %5, %arg3, %arg4, %arg5, %arg6) : (!tt.ptr<f32>, !tt.ptr<i64>, !tt.ptr<f32>, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_scatter_sum_f32_flat_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i64>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_scatter_sum_f32_flat} {
    %c256 = arith.constant 256 : index
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg6 : i32 to index
    %3 = arith.muli %arg3, %arg4 : i32
    %4 = arith.extsi %arg4 : i32 to i64
    %5 = arith.muli %0, %c256_i32 : i32
    %6 = tt.make_range 0 to 256 : tensor<256xindex>
    %7 = arith.index_cast %6 : tensor<256xindex> to tensor<256xi32>
    %8 = tt.splat %5 : i32 -> tensor<256xi32>
    %9 = arith.addi %8, %7 : tensor<256xi32>
    %10 = tt.splat %3 : i32 -> tensor<256xi32>
    %11 = arith.divsi %9, %10 : tensor<256xi32>
    %12 = tt.splat %arg4 : i32 -> tensor<256xi32>
    %13 = arith.remsi %9, %12 : tensor<256xi32>
    %14 = tt.splat %2 : index -> tensor<256xindex>
    %15 = tt.splat %1 : index -> tensor<256xindex>
    %16 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%6, %14, %15) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %17 = arith.muli %1, %c256 : index
    %18 = tt.splat %17 : index -> tensor<256xindex>
    %19 = arith.addi %6, %18 : tensor<256xindex>
    %20 = tt.addptr %arg1, %19 : !tt.ptr<i64>, tensor<256xindex> -> tensor<256x!tt.ptr<i64>>
    %21 = tt.load %20 mask %16 : tensor<256xi1> : tensor<256x!tt.ptr<i64>> -> tensor<256xi64>
    %22 = tt.splat %arg5 : i32 -> tensor<256xi32>
    %23 = arith.muli %11, %22 : tensor<256xi32>
    %24 = arith.muli %23, %12 : tensor<256xi32>
    %25 = arith.index_cast %24 : tensor<256xi32> to tensor<256xindex>
    %26 = tt.splat %4 : i64 -> tensor<256xi64>
    %27 = arith.muli %21, %26 : tensor<256xi64>
    %28 = arith.index_cast %27 : tensor<256xi64> to tensor<256xindex>
    %29 = arith.index_cast %13 : tensor<256xi32> to tensor<256xindex>
    %30 = arith.addi %29, %28 : tensor<256xindex>
    %31 = arith.addi %30, %25 : tensor<256xindex>
    %32 = tt.addptr %arg0, %19 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %33 = tt.load %32 mask %16 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %34 = tt.addptr %arg2, %31 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %35 = tt.atomic_rmw fadd %34, %33 mask %16 : tensor<256xi1> sem = relaxed scope = gpu : tensor<256x!tt.ptr<f32>>, tensor<256xf32> -> tensor<256xf32>
    return
  }
}
