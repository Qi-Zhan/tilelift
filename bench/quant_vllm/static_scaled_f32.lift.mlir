module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_quant_vllm_static_scaled_f32(%arg0: memref<?xf32>, %arg1: memref<?xi8>, %arg2: i32, %arg3: i32, %arg4: f32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%0)) {
      %1 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 1 : i32} : <i8>
      func.call @launch_hecbench_master_quant_vllm_static_scaled_f32_block(%1, %2, %arg2, %arg3, %arg4) : (!tt.ptr<f32>, !tt.ptr<i8>, i32, i32, f32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_quant_vllm_static_scaled_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<i8>, %arg2: i32, %arg3: i32, %arg4: f32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 1024>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_quant_vllm_static_scaled_f32} {
    %c5137 = arith.constant 5137 : index
    %c1024 = arith.constant 1024 : index
    %c6160 = arith.constant 6160 : index
    %c-1 = arith.constant -1 : index
    %cst = arith.constant -1.280000e+02 : f32
    %cst_0 = arith.constant 1.270000e+02 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_range 0 to 1024 : tensor<1024xindex>
    affine.for %arg5 = 0 to 6 {
      %3 = tt.splat %c-1 : index -> tensor<1024xindex>
      %4 = arith.muli %2, %3 : tensor<1024xindex>
      %5 = tt.splat %c6160 : index -> tensor<1024xindex>
      %6 = arith.addi %4, %5 : tensor<1024xindex>
      %7 = tt.splat %c1024 : index -> tensor<1024xindex>
      %8 = arith.divsi %6, %7 : tensor<1024xindex>
      %9 = tt.splat %arg5 : index -> tensor<1024xindex>
      %10 = arith.cmpi slt, %9, %8 : tensor<1024xindex>
      %11 = arith.muli %1, %c5137 : index
      %12 = tt.splat %11 : index -> tensor<1024xindex>
      %13 = arith.addi %2, %12 : tensor<1024xindex>
      %14 = arith.muli %arg5, %c1024 : index
      %15 = tt.splat %14 : index -> tensor<1024xindex>
      %16 = arith.addi %13, %15 : tensor<1024xindex>
      %17 = tt.addptr %arg0, %16 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      %18 = tt.load %17 mask %10 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %19 = tt.splat %arg4 : f32 -> tensor<1024xf32>
      %20 = arith.divf %18, %19 : tensor<1024xf32>
      %21 = math.roundeven %20 : tensor<1024xf32>
      %22 = tt.splat %cst : f32 -> tensor<1024xf32>
      %23 = arith.cmpf olt, %21, %22 : tensor<1024xf32>
      %24 = arith.select %23, %22, %21 : tensor<1024xi1>, tensor<1024xf32>
      %25 = tt.splat %cst_0 : f32 -> tensor<1024xf32>
      %26 = arith.cmpf ogt, %24, %25 : tensor<1024xf32>
      %27 = arith.select %26, %25, %24 : tensor<1024xi1>, tensor<1024xf32>
      %28 = arith.fptosi %27 : tensor<1024xf32> to tensor<1024xi8>
      %29 = tt.addptr %arg1, %16 : !tt.ptr<i8>, tensor<1024xindex> -> tensor<1024x!tt.ptr<i8>>
      tt.store %29, %28 mask %10 : tensor<1024xi1> : tensor<1024x!tt.ptr<i8>>, tensor<1024xi8>
    }
    return
  }
}
