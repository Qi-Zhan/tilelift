module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_rotary_f32_direct(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %arg6: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i64 = arith.constant 256 : i64
    %c255_i64 = arith.constant 255 : i64
    %0 = arith.addi %arg6, %c255_i64 : i64
    %1 = arith.divsi %0, %c256_i64 : i64
    %2 = arith.trunci %1 : i64 to i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg7) = (0) to (symbol(%3)) {
      %4 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %5 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      %9 = tt.make_ptr {tile.source_arg = 5 : i32} : <f32>
      func.call @launch_hecbench_master_rotary_f32_direct_block(%4, %5, %6, %7, %8, %9, %arg6) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_rotary_f32_direct_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<f32>, %arg6: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_rotary_f32_direct} {
    %c256 = arith.constant 256 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg6 : i64 to index
    %3 = tt.make_range 0 to 256 : tensor<256xindex>
    %4 = tt.splat %2 : index -> tensor<256xindex>
    %5 = tt.splat %1 : index -> tensor<256xindex>
    %6 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%3, %4, %5) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %7 = arith.muli %1, %c256 : index
    %8 = tt.splat %7 : index -> tensor<256xindex>
    %9 = arith.addi %3, %8 : tensor<256xindex>
    %10 = tt.addptr %arg2, %9 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %11 = tt.load %10 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %12 = tt.addptr %arg3, %9 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %13 = tt.load %12 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %14 = tt.addptr %arg4, %9 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %15 = tt.load %14 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %16 = tt.addptr %arg5, %9 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %17 = tt.load %16 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %18 = arith.mulf %11, %15 : tensor<256xf32>
    %19 = arith.mulf %13, %17 : tensor<256xf32>
    %20 = arith.subf %18, %19 : tensor<256xf32>
    %21 = tt.addptr %arg0, %9 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    tt.store %21, %20 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    %22 = arith.mulf %11, %17 : tensor<256xf32>
    %23 = arith.mulf %13, %15 : tensor<256xf32>
    %24 = arith.addf %22, %23 : tensor<256xf32>
    %25 = tt.addptr %arg1, %9 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    tt.store %25, %24 mask %6 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
