module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_moe_sum_topk2_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_moe_sum_topk2_f32_block(%1, %2, %arg2, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_moe_sum_topk2_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_moe_sum_topk2_f32} {
    %c12288 = arith.constant 12288 : index
    %c12288_i32 = arith.constant 12288 : i32
    %c1024 = arith.constant 1024 : index
    %cst = arith.constant 0.000000e+00 : f32
    %c24576_i64 = arith.constant 24576 : i64
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.extui %0 : i32 to i64
    %3 = arith.muli %2, %c24576_i64 : i64
    %4 = tt.make_range 0 to 1024 : tensor<1024xindex>
    affine.for %arg4 = 0 to 12 {
      %5 = arith.muli %arg4, %c1024 : index
      %6 = tt.splat %5 : index -> tensor<1024xindex>
      %7 = arith.addi %4, %6 : tensor<1024xindex>
      %8 = arith.index_cast %7 : tensor<1024xindex> to tensor<1024xi32>
      %9 = arith.extsi %8 : tensor<1024xi32> to tensor<1024xi64>
      %10 = tt.splat %cst : f32 -> tensor<1024xf32>
      %11 = affine.for %arg5 = 0 to 2 iter_args(%arg6 = %10) -> (tensor<1024xf32>) {
        %17 = arith.index_cast %arg5 : index to i32
        %18 = arith.muli %17, %c12288_i32 : i32
        %19 = arith.extsi %18 : i32 to i64
        %20 = arith.addi %3, %19 : i64
        %21 = tt.splat %20 : i64 -> tensor<1024xi64>
        %22 = arith.addi %21, %9 : tensor<1024xi64>
        %23 = arith.index_cast %22 : tensor<1024xi64> to tensor<1024xindex>
        %24 = tt.addptr %arg1, %23 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
        %25 = tt.load %24 {cache = 2 : i32} : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
        %26 = arith.addf %arg6, %25 : tensor<1024xf32>
        affine.yield %26 : tensor<1024xf32>
      }
      %12 = arith.muli %1, %c12288 : index
      %13 = tt.splat %12 : index -> tensor<1024xindex>
      %14 = arith.addi %4, %13 : tensor<1024xindex>
      %15 = arith.addi %14, %6 : tensor<1024xindex>
      %16 = tt.addptr %arg0, %15 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      tt.store %16, %11 : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    }
    return
  }
}
