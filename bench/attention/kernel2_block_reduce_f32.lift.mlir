#map = affine_map<()[s0] -> ((s0 + 255) floordiv 256)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_attention_kernel2_block_reduce_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg5 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      func.call @launch_hecbench_master_attention_kernel2_block_reduce_f32_block(%1, %2, %3, %4, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_attention_kernel2_block_reduce_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_attention_kernel2_block_reduce_f32} {
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c255 = arith.constant 255 : index
    %c-1 = arith.constant -1 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg5 : i32 to index
    %3 = arith.index_cast %arg4 : i32 to index
    %4 = tt.make_range 0 to 256 : tensor<256xindex>
    %5 = tt.splat %cst : f32 -> tensor<256xf32>
    %6 = tt.addptr %arg0, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %7 = tt.load %6 : !tt.ptr<f32> -> f32
    %8 = affine.for %arg6 = 0 to #map()[%3] iter_args(%arg7 = %5) -> (tensor<256xf32>) {
      %15 = tt.splat %c-1 : index -> tensor<256xindex>
      %16 = arith.muli %4, %15 : tensor<256xindex>
      %17 = tt.splat %3 : index -> tensor<256xindex>
      %18 = arith.addi %16, %17 : tensor<256xindex>
      %19 = tt.splat %c255 : index -> tensor<256xindex>
      %20 = arith.addi %18, %19 : tensor<256xindex>
      %21 = tt.splat %c256 : index -> tensor<256xindex>
      %22 = arith.divsi %20, %21 : tensor<256xindex>
      %23 = tt.splat %arg6 : index -> tensor<256xindex>
      %24 = arith.cmpi slt, %23, %22 : tensor<256xindex>
      %25 = arith.muli %arg6, %c256 : index
      %26 = tt.splat %25 : index -> tensor<256xindex>
      %27 = arith.addi %4, %26 : tensor<256xindex>
      %28 = tt.addptr %arg1, %27 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %29 = tt.load %28 mask %24 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %30 = math.exp %29 {tilelift.fast_math} : tensor<256xf32>
      %31 = tt.splat %7 : f32 -> tensor<256xf32>
      %32 = arith.divf %30, %31 : tensor<256xf32>
      %33 = tt.splat %2 : index -> tensor<256xindex>
      %34 = arith.muli %27, %33 : tensor<256xindex>
      %35 = tt.splat %1 : index -> tensor<256xindex>
      %36 = arith.addi %34, %35 : tensor<256xindex>
      %37 = tt.addptr %arg2, %36 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %38 = tt.load %37 mask %24 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %39 = arith.mulf %32, %38 : tensor<256xf32>
      %40 = arith.addf %arg7, %39 : tensor<256xf32>
      %41 = arith.select %24, %40, %arg7 : tensor<256xi1>, tensor<256xf32>
      affine.yield %41 : tensor<256xf32>
    }
    %9 = tt.reduce %8 axis = 0 attributes {mode = "bfly", tilelift.reduce.scope = "block"} {
    ^bb0(%arg6: f32, %arg7: f32):
      %15 = arith.addf %arg6, %arg7 : f32
      tt.reduce.return %15 : f32
    } : (tensor<256xf32>) -> f32
    %10 = tt.splat %9 : f32 -> tensor<256xf32>
    %11 = tt.splat %c0 : index -> tensor<256xindex>
    %12 = arith.cmpi eq, %11, %4 : tensor<256xindex>
    %13 = tt.addptr %arg3, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %14 = tt.splat %13 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    tt.store %14, %10 mask %12 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    return
  }
}
