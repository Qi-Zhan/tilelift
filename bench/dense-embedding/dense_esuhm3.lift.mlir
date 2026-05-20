module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_dense_embedding_esuhm3_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: memref<?xi32>, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg5 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 4 : i32} : <i32>
      func.call @launch_hecbench_master_dense_embedding_esuhm3_f32_block(%1, %2, %3, %arg3, %4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, !tt.ptr<i32>, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_dense_embedding_esuhm3_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: !tt.ptr<i32>, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_dense_embedding_esuhm3_f32} {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i32 to index
    %3 = tt.addptr %arg4, %1 : !tt.ptr<i32>, index -> !tt.ptr<i32>
    %4 = tt.load %3 : !tt.ptr<i32> -> i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.addi %1, %c1 : index
    %7 = tt.addptr %arg4, %6 : !tt.ptr<i32>, index -> !tt.ptr<i32>
    %8 = tt.load %7 : !tt.ptr<i32> -> i32
    %9 = arith.subi %8, %4 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = tt.make_range 0 to 256 : tensor<256xindex>
    scf.for %arg6 = %c0 to %10 step %c256 {
      %12 = tt.splat %arg6 : index -> tensor<256xindex>
      %13 = arith.addi %12, %11 : tensor<256xindex>
      %14 = tt.splat %10 : index -> tensor<256xindex>
      %15 = arith.cmpi slt, %13, %14 : tensor<256xindex>
      %16 = tt.splat %5 : index -> tensor<256xindex>
      %17 = arith.addi %16, %13 : tensor<256xindex>
      %18 = tt.addptr %arg0, %17 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %19 = tt.load %18 mask %15 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %20 = tt.splat %2 : index -> tensor<256xindex>
      %21 = arith.remsi %13, %20 : tensor<256xindex>
      %22 = arith.muli %1, %2 : index
      %23 = tt.splat %22 : index -> tensor<256xindex>
      %24 = arith.addi %23, %21 : tensor<256xindex>
      %25 = tt.addptr %arg1, %24 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %26 = tt.load %25 mask %15 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %27 = arith.addf %19, %26 : tensor<256xf32>
      %28 = tt.addptr %arg2, %17 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      tt.store %28, %27 mask %15 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
