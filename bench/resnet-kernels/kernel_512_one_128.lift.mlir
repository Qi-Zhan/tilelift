module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_resnet_kernel_512_one_128(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    affine.parallel (%arg5) = (0) to (49) {
      %0 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %1 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      func.call @launch_hecbench_master_resnet_kernel_512_one_128_block(%0, %1, %2, %3, %4) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_resnet_kernel_512_one_128_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 128, 4>, tile.block_threads = 512 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_resnet_kernel_512_one_128} {
    %c7 = arith.constant 7 : index
    %c127 = arith.constant 127 : index
    %c21 = arith.constant 21 : index
    %c85 = arith.constant 85 : index
    %c-2048 = arith.constant -2048 : index
    %c-512 = arith.constant -512 : index
    %c4 = arith.constant 4 : index
    %c10880 = arith.constant 10880 : index
    %c10752 = arith.constant 10752 : index
    %c2048 = arith.constant 2048 : index
    %c512 = arith.constant 512 : index
    %c128 = arith.constant 128 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %1, %c512 : index
    %3 = tt.make_range 0 to 512 : tensor<512xindex>
    %4 = tt.splat %2 : index -> tensor<512xindex>
    %5 = arith.addi %3, %4 : tensor<512xindex>
    %6 = tt.addptr %arg4, %5 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %7 = tt.splat %c127 : index -> tensor<512xindex>
    %8 = arith.andi %3, %7 : tensor<512xindex>
    %9 = tt.splat %1 : index -> tensor<512xindex>
    %10 = tt.splat %c2048 : index -> tensor<512xindex>
    %11 = arith.muli %9, %10 : tensor<512xindex>
    %12 = arith.addi %8, %11 : tensor<512xindex>
    %13 = tt.splat %c128 : index -> tensor<512xindex>
    %14 = arith.floordivsi %8, %13 : tensor<512xindex>
    %15 = tt.splat %c85 : index -> tensor<512xindex>
    %16 = arith.addi %14, %15 : tensor<512xindex>
    %17 = tt.splat %c4 : index -> tensor<512xindex>
    %18 = arith.floordivsi %16, %17 : tensor<512xindex>
    %19 = tt.splat %c-512 : index -> tensor<512xindex>
    %20 = arith.muli %18, %19 : tensor<512xindex>
    %21 = arith.addi %12, %20 : tensor<512xindex>
    %22 = tt.splat %c10880 : index -> tensor<512xindex>
    %23 = arith.addi %8, %22 : tensor<512xindex>
    %24 = tt.splat %c512 : index -> tensor<512xindex>
    %25 = arith.floordivsi %23, %24 : tensor<512xindex>
    %26 = arith.muli %25, %24 : tensor<512xindex>
    %27 = arith.addi %21, %26 : tensor<512xindex>
    %28 = arith.floordivsi %25, %17 : tensor<512xindex>
    %29 = tt.splat %c-2048 : index -> tensor<512xindex>
    %30 = arith.muli %28, %29 : tensor<512xindex>
    %31 = arith.addi %27, %30 : tensor<512xindex>
    %32 = arith.addi %31, %22 : tensor<512xindex>
    %33 = tt.addptr %arg0, %32 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %34 = tt.load %33 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
    %35 = tt.splat %c7 : index -> tensor<512xindex>
    %36 = arith.shrui %3, %35 : tensor<512xindex>
    %37 = arith.muli %36, %13 : tensor<512xindex>
    %38 = arith.addi %8, %37 : tensor<512xindex>
    %39 = arith.addi %38, %11 : tensor<512xindex>
    %40 = arith.addi %36, %14 : tensor<512xindex>
    %41 = arith.floordivsi %40, %17 : tensor<512xindex>
    %42 = arith.muli %41, %19 : tensor<512xindex>
    %43 = arith.addi %39, %42 : tensor<512xindex>
    %44 = arith.floordivsi %38, %24 : tensor<512xindex>
    %45 = arith.muli %44, %24 : tensor<512xindex>
    %46 = arith.addi %43, %45 : tensor<512xindex>
    %47 = arith.floordivsi %44, %17 : tensor<512xindex>
    %48 = arith.muli %47, %29 : tensor<512xindex>
    %49 = arith.addi %46, %48 : tensor<512xindex>
    %50 = tt.addptr %arg0, %49 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %51 = tt.load %50 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
    %52 = arith.mulf %34, %51 : tensor<512xf32>
    %53 = arith.floordivsi %14, %17 : tensor<512xindex>
    %54 = arith.muli %53, %19 : tensor<512xindex>
    %55 = arith.addi %12, %54 : tensor<512xindex>
    %56 = arith.floordivsi %8, %24 : tensor<512xindex>
    %57 = arith.muli %56, %24 : tensor<512xindex>
    %58 = arith.addi %55, %57 : tensor<512xindex>
    %59 = tt.splat %c21 : index -> tensor<512xindex>
    %60 = arith.addi %56, %59 : tensor<512xindex>
    %61 = arith.floordivsi %60, %17 : tensor<512xindex>
    %62 = arith.muli %61, %29 : tensor<512xindex>
    %63 = arith.addi %58, %62 : tensor<512xindex>
    %64 = tt.splat %c10752 : index -> tensor<512xindex>
    %65 = arith.addi %63, %64 : tensor<512xindex>
    %66 = tt.addptr %arg0, %65 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %67 = tt.load %66 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
    %68 = arith.addf %52, %67 : tensor<512xf32>
    %69 = tt.splat %cst : f32 -> tensor<512xf32>
    %70 = arith.cmpf ogt, %68, %69 : tensor<512xf32>
    %71 = arith.select %70, %68, %69 : tensor<512xi1>, tensor<512xf32>
    tt.store %6, %71 : tensor<512x!tt.ptr<f32>>, tensor<512xf32>
    return
  }
}
