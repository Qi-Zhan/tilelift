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
  func.func @launch_hgemm_naive_f16_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 32, 32>, tile.block_threads = 1024 : i64, tile.extracted_block, tile.source_func = @launch_hgemm_naive_f16} {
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
    %20 = tt.addptr %arg2, %19 : !tt.ptr<f16>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f16>>
    %21 = tt.splat %cst : f32 -> tensor<1024xf32>
    %22 = affine.for %arg6 = 0 to %2 iter_args(%arg7 = %21) -> (tensor<1024xf32>) {
      %29 = tt.splat %arg6 : index -> tensor<1024xindex>
      %30 = tt.splat %2 : index -> tensor<1024xindex>
      %31 = arith.muli %15, %30 : tensor<1024xindex>
      %32 = arith.addi %29, %31 : tensor<1024xindex>
      %33 = tt.addptr %arg0, %32 : !tt.ptr<f16>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f16>>
      %34 = arith.index_cast %arg3 : i32 to index
      %35 = tt.splat %34 : index -> tensor<1024xindex>
      %36 = tt.splat %12 : index -> tensor<1024xindex>
      %37 = tt.splat %6 : index -> tensor<1024xindex>
      %38 = tt.mask "(d0, d1)[s0, s1, s2, s3] : (-d0 - s2 * 32 + s0 - 1 >= 0, -d1 - s3 * 32 + s1 - 1 >= 0)"(%11, %5, %35, %17, %36, %37) : (tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>) -> tensor<1024xi1>
      %39 = tt.load %33 mask %38 : tensor<1024xi1> : tensor<1024x!tt.ptr<f16>> -> tensor<1024xf16>
      %40 = arith.extf %39 : tensor<1024xf16> to tensor<1024xf32>
      %41 = arith.muli %arg6, %16 : index
      %42 = tt.splat %41 : index -> tensor<1024xindex>
      %43 = arith.addi %42, %5 : tensor<1024xindex>
      %44 = arith.addi %43, %8 : tensor<1024xindex>
      %45 = tt.addptr %arg1, %44 : !tt.ptr<f16>, tensor<1024xindex> -> tensor<1024x!tt.ptr<f16>>
      %46 = tt.load %45 mask %38 : tensor<1024xi1> : tensor<1024x!tt.ptr<f16>> -> tensor<1024xf16>
      %47 = arith.extf %46 : tensor<1024xf16> to tensor<1024xf32>
      %48 = arith.mulf %40, %47 : tensor<1024xf32>
      %49 = arith.addf %arg7, %48 : tensor<1024xf32>
      affine.yield %49 : tensor<1024xf32>
    }
    %23 = arith.truncf %22 : tensor<1024xf32> to tensor<1024xf16>
    %24 = arith.index_cast %arg3 : i32 to index
    %25 = tt.splat %24 : index -> tensor<1024xindex>
    %26 = tt.splat %12 : index -> tensor<1024xindex>
    %27 = tt.splat %6 : index -> tensor<1024xindex>
    %28 = tt.mask "(d0, d1)[s0, s1, s2, s3] : (-d0 - s2 * 32 + s0 - 1 >= 0, -d1 - s3 * 32 + s1 - 1 >= 0)"(%11, %5, %25, %17, %26, %27) : (tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>, tensor<1024xindex>) -> tensor<1024xi1>
    tt.store %20, %23 mask %28 : tensor<1024xi1> : tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>
    return
  }
}
