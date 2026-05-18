module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_naive_f16(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c32_i32 = arith.constant 32 : i32
    %c31_i32 = arith.constant 31 : i32
    %0 = arith.addi %arg4, %c31_i32 : i32
    %1 = arith.divsi %0, %c32_i32 : i32
    %2 = arith.addi %arg3, %c31_i32 : i32
    %3 = arith.divsi %2, %c32_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f16>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f16>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f16>
      func.call @launch_hgemm_naive_f16_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<f16>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hgemm_naive_f16_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hgemm_naive_f16} {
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
      %29 = arith.muli %3, %c32 : index
      %30 = tt.splat %29 : index -> tensor<32x32xindex>
      %31 = arith.addi %11, %30 : tensor<32x32xindex>
      %32 = tt.splat %5 : index -> tensor<32x32xindex>
      %33 = arith.muli %31, %32 : tensor<32x32xindex>
      %34 = tt.splat %arg6 : index -> tensor<32x32xindex>
      %35 = arith.addi %34, %33 : tensor<32x32xindex>
      %36 = tt.addptr %arg0, %35 : !tt.ptr<f16>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f16>>
      %37 = tt.load %36 mask %16 : tensor<32x32xi1> : tensor<32x32x!tt.ptr<f16>> -> tensor<32x32xf16>
      %38 = arith.muli %arg6, %6 : index
      %39 = tt.splat %38 : index -> tensor<32x32xindex>
      %40 = arith.addi %39, %9 : tensor<32x32xindex>
      %41 = arith.muli %1, %c32 : index
      %42 = tt.splat %41 : index -> tensor<32x32xindex>
      %43 = arith.addi %40, %42 : tensor<32x32xindex>
      %44 = tt.addptr %arg1, %43 : !tt.ptr<f16>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f16>>
      %45 = tt.load %44 mask %16 : tensor<32x32xi1> : tensor<32x32x!tt.ptr<f16>> -> tensor<32x32xf16>
      %46 = arith.extf %37 : tensor<32x32xf16> to tensor<32x32xf32>
      %47 = arith.extf %45 : tensor<32x32xf16> to tensor<32x32xf32>
      %48 = arith.mulf %46, %47 : tensor<32x32xf32>
      %49 = arith.addf %arg7, %48 : tensor<32x32xf32>
      affine.yield %49 : tensor<32x32xf32>
    }
    %19 = arith.truncf %18 : tensor<32x32xf32> to tensor<32x32xf16>
    %20 = arith.muli %1, %c32 : index
    %21 = tt.splat %20 : index -> tensor<32x32xindex>
    %22 = arith.addi %9, %21 : tensor<32x32xindex>
    %23 = arith.muli %3, %c32 : index
    %24 = tt.splat %23 : index -> tensor<32x32xindex>
    %25 = arith.addi %11, %24 : tensor<32x32xindex>
    %26 = arith.muli %25, %13 : tensor<32x32xindex>
    %27 = arith.addi %22, %26 : tensor<32x32xindex>
    %28 = tt.addptr %arg2, %27 : !tt.ptr<f16>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f16>>
    tt.store %28, %19 mask %16 : tensor<32x32xi1> : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xf16>
    return
  }
}
