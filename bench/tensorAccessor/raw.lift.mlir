module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_tensor_accessor_raw(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i64, %arg4: i64, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %0 = arith.addi %arg3, %c255_i64 : i64
    %1 = arith.divsi %0, %c256_i64 : i64
    %2 = arith.trunci %1 : i64 to i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%3)) {
      %4 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %5 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_tensor_accessor_raw_block(%4, %5, %6, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i64, i64, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_tensor_accessor_raw_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i64, %arg4: i64, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_tensor_accessor_raw} {
    %c256 = arith.constant 256 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i64 to index
    %3 = arith.index_cast %arg4 : i64 to index
    %4 = tt.make_range 0 to 256 : tensor<256xindex>
    %5 = tt.splat %2 : index -> tensor<256xindex>
    %6 = tt.splat %1 : index -> tensor<256xindex>
    %7 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%4, %5, %6) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %8 = tt.splat %cst : f32 -> tensor<256xf32>
    %9 = affine.for %arg6 = 0 to %3 iter_args(%arg7 = %8) -> (tensor<256xf32>) {
      %14 = arith.muli %1, %c256 : index
      %15 = tt.splat %14 : index -> tensor<256xindex>
      %16 = arith.addi %4, %15 : tensor<256xindex>
      %17 = tt.splat %3 : index -> tensor<256xindex>
      %18 = arith.muli %16, %17 : tensor<256xindex>
      %19 = tt.splat %arg6 : index -> tensor<256xindex>
      %20 = arith.addi %19, %18 : tensor<256xindex>
      %21 = tt.addptr %arg1, %20 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %22 = tt.load %21 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %23 = tt.addptr %arg2, %arg6 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %24 = tt.splat %23 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
      %25 = tt.load %24 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %26 = arith.mulf %22, %25 : tensor<256xf32>
      %27 = arith.addf %arg7, %26 : tensor<256xf32>
      affine.yield %27 : tensor<256xf32>
    }
    %10 = arith.muli %1, %c256 : index
    %11 = tt.splat %10 : index -> tensor<256xindex>
    %12 = arith.addi %4, %11 : tensor<256xindex>
    %13 = tt.addptr %arg0, %12 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    tt.store %13, %9 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
