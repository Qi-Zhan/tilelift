module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_qkv_add_bias_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    affine.parallel (%arg5) = (0) to (36864) {
      %0 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %1 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_qkv_add_bias_f32_block(%0, %1, %arg2, %arg3, %arg4) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_qkv_add_bias_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_qkv_add_bias_f32} {
    %c256 = arith.constant 256 : index
    %c0 = arith.constant 0 : index
    %c256_i32 = arith.constant 256 : i32
    %c2304 = arith.constant 2304 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %0, %c256_i32 : i32
    %3 = tt.make_range 0 to 256 : tensor<256xindex>
    %4 = arith.index_cast %3 : tensor<256xindex> to tensor<256xi32>
    %5 = tt.splat %2 : i32 -> tensor<256xi32>
    %6 = arith.addi %5, %4 : tensor<256xi32>
    %7 = arith.index_cast %6 : tensor<256xi32> to tensor<256xindex>
    %8 = tt.splat %c2304 : index -> tensor<256xindex>
    %9 = arith.remsi %7, %8 : tensor<256xindex>
    %10 = arith.addi %9, %8 : tensor<256xindex>
    %11 = tt.splat %c0 : index -> tensor<256xindex>
    %12 = arith.cmpi slt, %9, %11 : tensor<256xindex>
    %13 = arith.select %12, %10, %9 : tensor<256xi1>, tensor<256xindex>
    %14 = tt.splat %1 : index -> tensor<256xindex>
    %15 = tt.mask "(d0)[s0] : (-d0 - s0 * 256 + 9437183 >= 0)"(%3, %14) : (tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %16 = tt.addptr %arg1, %13 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %17 = tt.load %16 mask %15 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %18 = arith.muli %1, %c256 : index
    %19 = tt.splat %18 : index -> tensor<256xindex>
    %20 = arith.addi %3, %19 : tensor<256xindex>
    %21 = tt.addptr %arg0, %20 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %22 = tt.load %21 mask %15 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %23 = arith.addf %22, %17 : tensor<256xf32>
    tt.store %21, %23 mask %15 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
