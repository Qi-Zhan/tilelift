module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_gelu_base_half_type_repaired(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.index_cast %arg2 : i32 to index
    affine.parallel (%arg5, %arg6) = (0, 0) to (symbol(%0), symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <f16>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <f16>
      func.call @launch_hecbench_master_gelu_base_half_type_repaired_block(%2, %3, %arg2, %arg3, %arg4) : (!tt.ptr<f16>, !tt.ptr<f16>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_gelu_base_half_type_repaired_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 512>, tile.block_threads = 512 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_gelu_base_half_type_repaired} {
    %c5184 = arith.constant 5184 : index
    %c512 = arith.constant 512 : index
    %c5695 = arith.constant 5695 : index
    %c-1 = arith.constant -1 : index
    %cst = arith.constant 5.000000e-01 : f32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %cst_1 = arith.constant 0.797884583 : f32
    %cst_2 = arith.constant 4.471500e-02 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    %5 = tt.make_range 0 to 512 : tensor<512xindex>
    affine.for %arg5 = 0 to 11 {
      %6 = tt.splat %c-1 : index -> tensor<512xindex>
      %7 = arith.muli %5, %6 : tensor<512xindex>
      %8 = tt.splat %c5695 : index -> tensor<512xindex>
      %9 = arith.addi %7, %8 : tensor<512xindex>
      %10 = tt.splat %c512 : index -> tensor<512xindex>
      %11 = arith.divsi %9, %10 : tensor<512xindex>
      %12 = tt.splat %arg5 : index -> tensor<512xindex>
      %13 = arith.cmpi slt, %12, %11 : tensor<512xindex>
      %14 = arith.muli %arg5, %c512 : index
      %15 = tt.splat %14 : index -> tensor<512xindex>
      %16 = arith.addi %5, %15 : tensor<512xindex>
      %17 = arith.muli %1, %c5184 : index
      %18 = tt.splat %17 : index -> tensor<512xindex>
      %19 = arith.addi %16, %18 : tensor<512xindex>
      %20 = arith.muli %3, %4 : index
      %21 = arith.muli %20, %c5184 : index
      %22 = tt.splat %21 : index -> tensor<512xindex>
      %23 = arith.addi %19, %22 : tensor<512xindex>
      %24 = tt.addptr %arg0, %23 : !tt.ptr<f16>, tensor<512xindex> -> tensor<512x!tt.ptr<f16>>
      %25 = tt.load %24 mask %13 : tensor<512xi1> : tensor<512x!tt.ptr<f16>> -> tensor<512xf16>
      %26 = tt.addptr %arg1, %16 : !tt.ptr<f16>, tensor<512xindex> -> tensor<512x!tt.ptr<f16>>
      %27 = tt.load %26 mask %13 : tensor<512xi1> : tensor<512x!tt.ptr<f16>> -> tensor<512xf16>
      %28 = arith.addf %25, %27 : tensor<512xf16>
      %29 = arith.extf %28 : tensor<512xf16> to tensor<512xf32>
      %30 = tt.splat %cst : f32 -> tensor<512xf32>
      %31 = arith.mulf %29, %30 : tensor<512xf32>
      %32 = tt.splat %cst_2 : f32 -> tensor<512xf32>
      %33 = arith.mulf %29, %32 : tensor<512xf32>
      %34 = arith.mulf %33, %29 : tensor<512xf32>
      %35 = arith.mulf %34, %29 : tensor<512xf32>
      %36 = arith.addf %29, %35 : tensor<512xf32>
      %37 = tt.splat %cst_1 : f32 -> tensor<512xf32>
      %38 = arith.mulf %36, %37 : tensor<512xf32>
      %39 = math.tanh %38 : tensor<512xf32>
      %40 = tt.splat %cst_0 : f32 -> tensor<512xf32>
      %41 = arith.addf %39, %40 : tensor<512xf32>
      %42 = arith.mulf %31, %41 : tensor<512xf32>
      %43 = arith.truncf %42 : tensor<512xf32> to tensor<512xf16>
      tt.store %24, %43 mask %13 : tensor<512xi1> : tensor<512x!tt.ptr<f16>>, tensor<512xf16>
    }
    return
  }
}
