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
  func.func @launch_sgemm_naive_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_sgemm_naive_f32} {
    %c32 = arith.constant 32 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    %5 = arith.index_cast %arg5 : i32 to index
    %6 = arith.index_cast %arg4 : i32 to index
    %7 = tt.make_range 0 to 32 : tensor<32xindex>
    %8 = tt.expand_dims %7, 1 : tensor<32xindex> -> tensor<32x1xindex>
    %9 = tt.broadcast %8 : tensor<32x1xindex> -> tensor<32x32xindex>
    %10 = tt.expand_dims %7, 0 : tensor<32xindex> -> tensor<1x32xindex>
    %11 = tt.broadcast %10 : tensor<1x32xindex> -> tensor<32x32xindex>
    %12 = tt.splat %4 : index -> tensor<32x32xindex>
    %13 = tt.splat %6 : index -> tensor<32x32xindex>
    %14 = tt.splat %3 : index -> tensor<32x32xindex>
    %15 = tt.splat %1 : index -> tensor<32x32xindex>
    %16 = tt.mask "(d0, d1)[s0, s1, s2, s3] : (-d0 - s2 * 32 + s0 - 1 >= 0, -d1 - s3 * 32 + s1 - 1 >= 0)"(%11, %9, %12, %13, %14, %15) : (tensor<32x32xindex>, tensor<32x32xindex>, tensor<32x32xindex>, tensor<32x32xindex>, tensor<32x32xindex>, tensor<32x32xindex>) -> tensor<32x32xi1>
    %17 = tt.splat %cst : f32 -> tensor<32x32xf32>
    %18 = affine.for %arg6 = 0 to %5 iter_args(%arg7 = %17) -> (tensor<32x32xf32>) {
      %28 = arith.muli %3, %c32 : index
      %29 = tt.splat %28 : index -> tensor<32x32xindex>
      %30 = arith.addi %11, %29 : tensor<32x32xindex>
      %31 = tt.splat %5 : index -> tensor<32x32xindex>
      %32 = arith.muli %30, %31 : tensor<32x32xindex>
      %33 = tt.splat %arg6 : index -> tensor<32x32xindex>
      %34 = arith.addi %33, %32 : tensor<32x32xindex>
      %35 = tt.addptr %arg0, %34 : !tt.ptr<f32>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f32>>
      %36 = tt.load %35 mask %16 : tensor<32x32xi1> : tensor<32x32x!tt.ptr<f32>> -> tensor<32x32xf32>
      %37 = arith.muli %arg6, %6 : index
      %38 = tt.splat %37 : index -> tensor<32x32xindex>
      %39 = arith.addi %38, %9 : tensor<32x32xindex>
      %40 = arith.muli %1, %c32 : index
      %41 = tt.splat %40 : index -> tensor<32x32xindex>
      %42 = arith.addi %39, %41 : tensor<32x32xindex>
      %43 = tt.addptr %arg1, %42 : !tt.ptr<f32>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f32>>
      %44 = tt.load %43 mask %16 : tensor<32x32xi1> : tensor<32x32x!tt.ptr<f32>> -> tensor<32x32xf32>
      %45 = arith.mulf %36, %44 : tensor<32x32xf32>
      %46 = arith.addf %arg7, %45 : tensor<32x32xf32>
      affine.yield %46 : tensor<32x32xf32>
    }
    %19 = arith.muli %1, %c32 : index
    %20 = tt.splat %19 : index -> tensor<32x32xindex>
    %21 = arith.addi %9, %20 : tensor<32x32xindex>
    %22 = arith.muli %3, %c32 : index
    %23 = tt.splat %22 : index -> tensor<32x32xindex>
    %24 = arith.addi %11, %23 : tensor<32x32xindex>
    %25 = arith.muli %24, %13 : tensor<32x32xindex>
    %26 = arith.addi %21, %25 : tensor<32x32xindex>
    %27 = tt.addptr %arg2, %26 : !tt.ptr<f32>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f32>>
    tt.store %27, %18 mask %16 : tensor<32x32xi1> : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xf32>
    return
  }
}
