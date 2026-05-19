module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_softmax_naive_f32(%arg0: i32, %arg1: i32, %arg2: memref<?xf32>, %arg3: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %0 = arith.addi %arg0, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%2)) {
      %3 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      func.call @launch_hecbench_master_softmax_naive_f32_block(%arg0, %arg1, %3, %4) : (i32, i32, !tt.ptr<f32>, !tt.ptr<f32>) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_softmax_naive_f32_block(%arg0: i32, %arg1: i32, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_softmax_naive_f32} {
    %c256 = arith.constant 256 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg1 : i32 to index
    %3 = arith.index_cast %arg0 : i32 to index
    %4 = tt.make_range 0 to 256 : tensor<256xindex>
    %5 = tt.splat %3 : index -> tensor<256xindex>
    %6 = tt.splat %1 : index -> tensor<256xindex>
    %7 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%4, %5, %6) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %8 = arith.muli %1, %c256 : index
    %9 = tt.splat %8 : index -> tensor<256xindex>
    %10 = arith.addi %4, %9 : tensor<256xindex>
    %11 = tt.splat %2 : index -> tensor<256xindex>
    %12 = arith.muli %10, %11 : tensor<256xindex>
    %13 = tt.addptr %arg2, %12 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %14 = tt.load %13 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %15 = affine.for %arg4 = 0 to %2 iter_args(%arg5 = %14) -> (tensor<256xf32>) {
      %18 = tt.splat %arg4 : index -> tensor<256xindex>
      %19 = arith.addi %18, %12 : tensor<256xindex>
      %20 = tt.addptr %arg2, %19 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %21 = tt.load %20 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %22 = arith.maximumf %arg5, %21 : tensor<256xf32>
      affine.yield %22 : tensor<256xf32>
    }
    %16 = tt.splat %cst : f32 -> tensor<256xf32>
    %17 = affine.for %arg4 = 0 to %2 iter_args(%arg5 = %16) -> (tensor<256xf32>) {
      %18 = tt.splat %arg4 : index -> tensor<256xindex>
      %19 = arith.addi %18, %12 : tensor<256xindex>
      %20 = tt.addptr %arg2, %19 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %21 = tt.load %20 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %22 = arith.subf %21, %15 : tensor<256xf32>
      %23 = math.exp %22 : tensor<256xf32>
      %24 = arith.addf %arg5, %23 : tensor<256xf32>
      affine.yield %24 : tensor<256xf32>
    }
    affine.for %arg4 = 0 to %2 {
      %18 = tt.splat %arg4 : index -> tensor<256xindex>
      %19 = arith.addi %18, %12 : tensor<256xindex>
      %20 = tt.addptr %arg2, %19 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %21 = tt.load %20 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %22 = arith.subf %21, %15 : tensor<256xf32>
      %23 = math.exp %22 : tensor<256xf32>
      %24 = arith.divf %23, %17 : tensor<256xf32>
      %25 = tt.addptr %arg3, %19 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      tt.store %25, %24 mask %7 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
