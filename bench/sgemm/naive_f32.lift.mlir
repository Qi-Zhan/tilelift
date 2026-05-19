module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_naive_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c32_i32 = arith.constant 32 : i32
    %c31_i32 = arith.constant 31 : i32
    %0 = arith.addi %arg4, %c31_i32 : i32
    %1 = arith.divsi %0, %c32_i32 : i32
    %2 = arith.addi %arg3, %c31_i32 : i32
    %3 = arith.divsi %2, %c32_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_sgemm_naive_f32_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_naive_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 32, 32>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_sgemm_naive_f32} {
    %c5 = arith.constant 5 : index
    %c31 = arith.constant 31 : index
    %c32 = arith.constant 32 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.index_cast %arg5 : i32 to index
    %3 = tt.make_range 0 to 1024 : tensor<1024xindex>
    %4 = tt.splat %c31 : index -> tensor<1024xindex>
    %5 = arith.andi %3, %4 : tensor<1024xindex>
    %6 = arith.index_cast %0 : i32 to index
    %7 = arith.muli %6, %c32 : index
    %8 = tt.splat %7 : index -> tensor<1024xindex>
    %9 = arith.addi %5, %8 : tensor<1024xindex>
    %10 = tt.splat %c5 : index -> tensor<1024xindex>
    %11 = arith.shrui %3, %10 : tensor<1024xindex>
    %12 = arith.index_cast %1 : i32 to index
    %13 = arith.muli %12, %c32 : index
    %14 = tt.splat %13 : index -> tensor<1024xindex>
    %15 = arith.addi %11, %14 : tensor<1024xindex>
    %16 = arith.index_cast %arg4 : i32 to index
    %17 = tt.splat %16 : index -> tensor<1024xindex>
    %18 = arith.muli %15, %17 : tensor<1024xindex>
    %19 = arith.addi %9, %18 : tensor<1024xindex>
    %20 = tt.addptr %arg2, %19 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
    %21 = tt.splat %cst : f32 -> tensor<1024xf32>
    %22 = affine.for %arg6 = 0 to %2 iter_args(%arg7 = %21) -> (tensor<1024xf32>) {
      %28 = tt.splat %arg6 : index -> tensor<1024xindex>
      %29 = tt.splat %2 : index -> tensor<1024xindex>
      %30 = arith.muli %15, %29 : tensor<1024xindex>
      %31 = arith.addi %28, %30 : tensor<1024xindex>
      %32 = tt.addptr %arg0, %31 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      %33 = arith.index_cast %arg3 : i32 to index
      %34 = tt.splat %33 : index -> tensor<1024xindex>
      %35 = tt.splat %12 : index -> tensor<1024xindex>
      %36 = tt.splat %6 : index -> tensor<1024xindex>
      %37 = tt.mask "(d0, d1)[s0, s1, s2, s3] : (-d0 - s2 * 32 + s0 - 1 >= 0, -d1 - s3 * 32 + s1 - 1 >= 0)"(%11, %5, %34, %17, %35, %36) : (tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>) -> tensor<1024xi1>
      %38 = tt.load %32 mask %37 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %39 = arith.muli %arg6, %16 : index
      %40 = tt.splat %39 : index -> tensor<1024xindex>
      %41 = arith.addi %40, %5 : tensor<1024xindex>
      %42 = arith.addi %41, %8 : tensor<1024xindex>
      %43 = tt.addptr %arg1, %42 : !tt.ptr<f32>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f32>>
      %44 = tt.load %43 mask %37 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>> -> tensor<1024xf32>
      %45 = arith.mulf %38, %44 : tensor<1024xf32>
      %46 = arith.addf %arg7, %45 : tensor<1024xf32>
      affine.yield %46 : tensor<1024xf32>
    }
    %23 = arith.index_cast %arg3 : i32 to index
    %24 = tt.splat %23 : index -> tensor<1024xindex>
    %25 = tt.splat %12 : index -> tensor<1024xindex>
    %26 = tt.splat %6 : index -> tensor<1024xindex>
    %27 = tt.mask "(d0, d1)[s0, s1, s2, s3] : (-d0 - s2 * 32 + s0 - 1 >= 0, -d1 - s3 * 32 + s1 - 1 >= 0)"(%11, %5, %24, %17, %25, %26) : (tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>) -> tensor<1024xi1>
    tt.store %20, %22 mask %27 : tensor<1024xi1> : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>
    return
  }
}
