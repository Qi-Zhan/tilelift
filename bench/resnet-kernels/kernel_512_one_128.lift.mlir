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
    %c10240 = arith.constant 10240 : index
    %c10880 = arith.constant 10880 : index
    %c10752 = arith.constant 10752 : index
    %c512 = arith.constant 512 : index
    %c2048 = arith.constant 2048 : index
    %c128 = arith.constant 128 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_ptr {tile.alloc_shape = array<i64: 11008>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %3 = tt.make_range 0 to 128 : tensor<128xindex>
    %4 = tt.expand_dims %3, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %5 = tt.broadcast %4 : tensor<128x1xindex> -> tensor<128x4xindex>
    %6 = tt.make_range 0 to 4 : tensor<4xindex>
    %7 = tt.expand_dims %6, 0 : tensor<4xindex> -> tensor<1x4xindex>
    %8 = tt.broadcast %7 : tensor<1x4xindex> -> tensor<128x4xindex>
    %9 = tt.expand_dims %5, 2 : tensor<128x4xindex> -> tensor<128x4x1xindex>
    %10 = tt.broadcast %9 : tensor<128x4x1xindex> -> tensor<128x4x4xindex>
    %11 = tt.expand_dims %8, 2 : tensor<128x4xindex> -> tensor<128x4x1xindex>
    %12 = tt.broadcast %11 : tensor<128x4x1xindex> -> tensor<128x4x4xindex>
    %13 = tt.splat %c128 : index -> tensor<128x4x4xindex>
    %14 = arith.muli %12, %13 : tensor<128x4x4xindex>
    %15 = arith.addi %10, %14 : tensor<128x4x4xindex>
    %16 = tt.expand_dims %7, 0 : tensor<1x4xindex> -> tensor<1x1x4xindex>
    %17 = tt.broadcast %16 : tensor<1x1x4xindex> -> tensor<128x4x4xindex>
    %18 = tt.splat %c512 : index -> tensor<128x4x4xindex>
    %19 = arith.muli %17, %18 : tensor<128x4x4xindex>
    %20 = arith.addi %15, %19 : tensor<128x4x4xindex>
    %21 = tt.addptr %2, %20 : !tt.ptr<f32>, tensor<128x4x4xindex> -> tensor<128x4x4x!tt.ptr<f32>>
    %22 = tt.splat %1 : index -> tensor<128x4x4xindex>
    %23 = tt.splat %c2048 : index -> tensor<128x4x4xindex>
    %24 = arith.muli %22, %23 : tensor<128x4x4xindex>
    %25 = arith.addi %15, %24 : tensor<128x4x4xindex>
    %26 = arith.addi %25, %19 : tensor<128x4x4xindex>
    %27 = tt.addptr %arg0, %26 : !tt.ptr<f32>, tensor<128x4x4xindex> -> tensor<128x4x4x!tt.ptr<f32>>
    %28 = tt.load %27 : tensor<128x4x4x!tt.ptr<f32>> -> tensor<128x4x4xf32>
    tt.store %21, %28 : tensor<128x4x4x!tt.ptr<f32>>, tensor<128x4x4xf32>
    %29 = tt.make_range 0 to 512 : tensor<512xindex>
    %30 = tt.splat %c127 : index -> tensor<512xindex>
    %31 = arith.andi %29, %30 : tensor<512xindex>
    %32 = tt.splat %c10752 : index -> tensor<512xindex>
    %33 = arith.addi %31, %32 : tensor<512xindex>
    %34 = tt.addptr %2, %33 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %35 = tt.addptr %arg2, %31 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %36 = tt.load %35 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
    tt.store %34, %36 : tensor<512x!tt.ptr<f32>>, tensor<512xf32>
    %37 = tt.splat %c10880 : index -> tensor<512xindex>
    %38 = arith.addi %31, %37 : tensor<512xindex>
    %39 = tt.addptr %2, %38 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %40 = tt.addptr %arg3, %31 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %41 = tt.load %40 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
    tt.store %39, %41 : tensor<512x!tt.ptr<f32>>, tensor<512xf32>
    %42 = tt.splat %c10240 : index -> tensor<512xindex>
    %43 = arith.addi %29, %42 : tensor<512xindex>
    %44 = tt.addptr %2, %43 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %45 = tt.splat %cst : f32 -> tensor<512xf32>
    tt.store %44, %45 : tensor<512x!tt.ptr<f32>>, tensor<512xf32>
    affine.for %arg5 = 0 to 512 step 64 {
      affine.for %arg6 = 0 to 16 {
        %57 = arith.muli %arg5, %c128 : index
        %58 = tt.splat %57 : index -> tensor<512xindex>
        %59 = arith.addi %29, %58 : tensor<512xindex>
        %60 = arith.muli %arg6, %c512 : index
        %61 = tt.splat %60 : index -> tensor<512xindex>
        %62 = arith.addi %59, %61 : tensor<512xindex>
        %63 = tt.addptr %arg1, %62 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %64 = tt.load %63 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %65 = arith.addi %29, %61 : tensor<512xindex>
        %66 = tt.splat %c2048 : index -> tensor<512xindex>
        %67 = arith.addi %65, %66 : tensor<512xindex>
        %68 = tt.addptr %2, %67 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        tt.store %68, %64 : tensor<512x!tt.ptr<f32>>, tensor<512xf32>
      }
      affine.for %arg6 = 0 to 64 {
        %57 = tt.load %44 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %58 = tt.splat %c7 : index -> tensor<512xindex>
        %59 = arith.shrui %29, %58 : tensor<512xindex>
        %60 = tt.splat %c512 : index -> tensor<512xindex>
        %61 = arith.muli %59, %60 : tensor<512xindex>
        %62 = tt.splat %arg5 : index -> tensor<512xindex>
        %63 = arith.addi %61, %62 : tensor<512xindex>
        %64 = tt.splat %arg6 : index -> tensor<512xindex>
        %65 = arith.addi %63, %64 : tensor<512xindex>
        %66 = tt.addptr %2, %65 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %67 = tt.load %66 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %68 = arith.muli %arg6, %c128 : index
        %69 = tt.splat %68 : index -> tensor<512xindex>
        %70 = arith.addi %31, %69 : tensor<512xindex>
        %71 = tt.splat %c2048 : index -> tensor<512xindex>
        %72 = arith.addi %70, %71 : tensor<512xindex>
        %73 = tt.addptr %2, %72 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %74 = tt.load %73 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %75 = arith.mulf %67, %74 : tensor<512xf32>
        %76 = arith.addf %57, %75 : tensor<512xf32>
        tt.store %44, %76 : tensor<512x!tt.ptr<f32>>, tensor<512xf32>
      }
    }
    %46 = arith.muli %1, %c512 : index
    %47 = tt.splat %46 : index -> tensor<512xindex>
    %48 = arith.addi %29, %47 : tensor<512xindex>
    %49 = tt.addptr %arg4, %48 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %50 = tt.load %39 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
    %51 = tt.load %44 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
    %52 = arith.mulf %50, %51 : tensor<512xf32>
    %53 = tt.load %34 : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
    %54 = arith.addf %52, %53 : tensor<512xf32>
    %55 = arith.cmpf ogt, %54, %45 : tensor<512xf32>
    %56 = arith.select %55, %54, %45 : tensor<512xi1>, tensor<512xf32>
    tt.store %49, %56 : tensor<512x!tt.ptr<f32>>, tensor<512xf32>
    return
  }
}
