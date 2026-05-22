module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_softmax_online3_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg2 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_softmax_online3_f32_block(%1, %2, %arg2, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_softmax_online3_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_softmax_online3_f32} {
    %c-1 = arith.constant -1 : index
    %c255 = arith.constant 255 : index
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i32 to index
    %3 = tt.make_ptr {tile.alloc_shape = array<i64: 1024>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %4 = tt.make_range 0 to 256 : tensor<256xindex>
    %5 = arith.cmpi slt, %2, %c0 : index
    %6 = arith.select %5, %c0, %2 : index
    %7 = arith.addi %6, %c255 : index
    %8 = arith.divsi %7, %c256 : index
    %9 = tt.addptr %3, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %10 = tt.load %9 : !tt.ptr<f32> -> f32
    %11 = tt.splat %10 : f32 -> tensor<256xf32>
    scf.for %arg4 = %c0 to %8 step %c1 {
      %12 = arith.muli %arg4, %c256 : index
      %13 = tt.splat %12 : index -> tensor<256xindex>
      %14 = arith.addi %4, %13 : tensor<256xindex>
      %15 = tt.splat %2 : index -> tensor<256xindex>
      %16 = arith.cmpi slt, %14, %15 : tensor<256xindex>
      %17 = arith.muli %1, %2 : index
      %18 = tt.splat %17 : index -> tensor<256xindex>
      %19 = arith.addi %4, %18 : tensor<256xindex>
      %20 = tt.splat %c-1 : index -> tensor<256xindex>
      %21 = arith.muli %4, %20 : tensor<256xindex>
      %22 = arith.addi %21, %14 : tensor<256xindex>
      %23 = tt.splat %c256 : index -> tensor<256xindex>
      %24 = arith.divsi %22, %23 : tensor<256xindex>
      %25 = arith.muli %24, %23 : tensor<256xindex>
      %26 = arith.addi %19, %25 : tensor<256xindex>
      %27 = tt.addptr %arg1, %26 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %28 = tt.load %27 mask %16 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %29 = arith.subf %28, %11 : tensor<256xf32>
      %30 = math.exp %29 : tensor<256xf32>
      %31 = arith.divf %30, %11 : tensor<256xf32>
      %32 = tt.addptr %arg0, %26 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      tt.store %32, %31 mask %16 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
    }
    return
  }
}
