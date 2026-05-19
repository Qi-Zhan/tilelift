module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_layout_aos_i32(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c64_i32 = arith.constant 64 : i32
    %0 = arith.divsi %arg2, %c64_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <i32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <i32>
      func.call @launch_hecbench_master_layout_aos_i32_block(%2, %3, %arg2, %arg3, %arg4) : (!tt.ptr<i32>, !tt.ptr<i32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_layout_aos_i32_block(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_layout_aos_i32} {
    %c4096 = arith.constant 4096 : index
    %c64 = arith.constant 64 : index
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %1, %c64 : index
    %3 = tt.make_range 0 to 64 : tensor<64xindex>
    %4 = tt.splat %2 : index -> tensor<64xindex>
    %5 = arith.addi %3, %4 : tensor<64xindex>
    %6 = tt.splat %c0_i32 : i32 -> tensor<64xi32>
    %7 = affine.for %arg5 = 0 to 4096 step 256 iter_args(%arg6 = %6) -> (tensor<64xi32>) {
      %9 = tt.make_range 0 to 256 : tensor<256xindex>
      %10 = tt.splat %arg5 : index -> tensor<256xindex>
      %11 = arith.addi %9, %10 : tensor<256xindex>
      %12 = tt.expand_dims %11, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %13 = tt.broadcast %12 : tensor<256x1xindex> -> tensor<256x64xindex>
      %14 = tt.expand_dims %5, 0 : tensor<64xindex> -> tensor<1x64xindex>
      %15 = tt.broadcast %14 : tensor<1x64xindex> -> tensor<256x64xindex>
      %16 = tt.splat %c4096 : index -> tensor<256x64xindex>
      %17 = arith.muli %15, %16 : tensor<256x64xindex>
      %18 = arith.addi %17, %13 : tensor<256x64xindex>
      %19 = tt.addptr %arg0, %18 : !tt.ptr<i32>, tensor<256x64xindex> -> tensor<256x64x!tt.ptr<i32>>
      %20 = tt.load %19 : tensor<256x64x!tt.ptr<i32>> -> tensor<256x64xi32>
      %21 = tt.reduce %20 axis = 0 {
      ^bb0(%arg7: i32, %arg8: i32):
        %23 = arith.addi %arg7, %arg8 : i32
        tt.reduce.return %23 : i32
      } : (tensor<256x64xi32>) -> tensor<64xi32>
      %22 = arith.addi %arg6, %21 : tensor<64xi32>
      affine.yield %22 : tensor<64xi32>
    }
    %8 = tt.addptr %arg1, %5 : !tt.ptr<i32>, tensor<64xindex> -> tensor<64x!tt.ptr<i32>>
    tt.store %8, %7 : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    return
  }
}
