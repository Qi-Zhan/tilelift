module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_upsample_forward1(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %0 = arith.extsi %arg2 : i32 to i64
    %1 = arith.extsi %arg3 : i32 to i64
    %2 = arith.muli %0, %1 : i64
    %3 = arith.extsi %arg4 : i32 to i64
    %4 = arith.muli %2, %3 : i64
    %5 = arith.extsi %arg5 : i32 to i64
    %6 = arith.muli %4, %5 : i64
    %7 = arith.addi %6, %c255_i64 : i64
    %8 = arith.divsi %7, %c256_i64 : i64
    %9 = arith.trunci %8 : i64 to i32
    %10 = arith.index_cast %9 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%10)) {
      %11 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %12 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_upsample_forward1_block(%11, %12, %arg2, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_upsample_forward1_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_upsample_forward1} {
    %c256 = arith.constant 256 : index
    %c256_i64 = arith.constant 256 : i64
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c2_i64 = arith.constant 2 : i64
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.extsi %arg2 : i32 to i64
    %3 = arith.extsi %arg3 : i32 to i64
    %4 = arith.muli %2, %3 : i64
    %5 = arith.extsi %arg4 : i32 to i64
    %6 = arith.extsi %arg5 : i32 to i64
    %7 = arith.index_cast %arg5 : i32 to index
    %8 = arith.muli %5, %c2_i64 : i64
    %9 = arith.muli %6, %c2_i64 : i64
    %10 = arith.muli %8, %9 : i64
    %11 = arith.muli %5, %6 : i64
    %12 = arith.muli %3, %11 : i64
    %13 = arith.muli %4, %11 : i64
    %14 = arith.index_cast %13 : i64 to index
    %15 = arith.muli %7, %c2 : index
    %16 = arith.extui %0 : i32 to i64
    %17 = arith.muli %16, %c256_i64 : i64
    %18 = tt.make_range 0 to 256 : tensor<256xindex>
    %19 = arith.index_cast %18 : tensor<256xindex> to tensor<256xi32>
    %20 = arith.extui %19 : tensor<256xi32> to tensor<256xi64>
    %21 = tt.splat %17 : i64 -> tensor<256xi64>
    %22 = arith.addi %21, %20 : tensor<256xi64>
    %23 = tt.splat %6 : i64 -> tensor<256xi64>
    %24 = arith.remsi %22, %23 : tensor<256xi64>
    %25 = arith.index_cast %24 : tensor<256xi64> to tensor<256xindex>
    %26 = arith.index_cast %22 : tensor<256xi64> to tensor<256xindex>
    %27 = tt.splat %7 : index -> tensor<256xindex>
    %28 = arith.remsi %26, %27 : tensor<256xindex>
    %29 = arith.addi %28, %27 : tensor<256xindex>
    %30 = tt.splat %c0 : index -> tensor<256xindex>
    %31 = arith.cmpi slt, %28, %30 : tensor<256xindex>
    %32 = arith.select %31, %29, %28 : tensor<256xi1>, tensor<256xindex>
    %33 = arith.divsi %22, %23 : tensor<256xi64>
    %34 = tt.splat %5 : i64 -> tensor<256xi64>
    %35 = arith.remsi %33, %34 : tensor<256xi64>
    %36 = tt.splat %c2_i64 : i64 -> tensor<256xi64>
    %37 = arith.muli %35, %36 : tensor<256xi64>
    %38 = tt.splat %9 : i64 -> tensor<256xi64>
    %39 = arith.muli %37, %38 : tensor<256xi64>
    %40 = arith.index_cast %39 : tensor<256xi64> to tensor<256xindex>
    %41 = arith.muli %35, %23 : tensor<256xi64>
    %42 = arith.index_cast %41 : tensor<256xi64> to tensor<256xindex>
    %43 = tt.splat %11 : i64 -> tensor<256xi64>
    %44 = arith.divsi %22, %43 : tensor<256xi64>
    %45 = tt.splat %3 : i64 -> tensor<256xi64>
    %46 = arith.remsi %44, %45 : tensor<256xi64>
    %47 = tt.splat %10 : i64 -> tensor<256xi64>
    %48 = arith.muli %46, %47 : tensor<256xi64>
    %49 = arith.index_cast %48 : tensor<256xi64> to tensor<256xindex>
    %50 = arith.muli %46, %43 : tensor<256xi64>
    %51 = arith.index_cast %50 : tensor<256xi64> to tensor<256xindex>
    %52 = tt.splat %12 : i64 -> tensor<256xi64>
    %53 = arith.divsi %22, %52 : tensor<256xi64>
    %54 = arith.muli %53, %45 : tensor<256xi64>
    %55 = arith.muli %54, %47 : tensor<256xi64>
    %56 = arith.index_cast %55 : tensor<256xi64> to tensor<256xindex>
    %57 = arith.muli %54, %43 : tensor<256xi64>
    %58 = arith.index_cast %57 : tensor<256xi64> to tensor<256xindex>
    %59 = arith.muli %1, %c256 : index
    %60 = tt.splat %59 : index -> tensor<256xindex>
    %61 = arith.addi %18, %60 : tensor<256xindex>
    %62 = tt.splat %14 : index -> tensor<256xindex>
    %63 = arith.cmpi slt, %61, %62 : tensor<256xindex>
    %64 = arith.addi %58, %51 : tensor<256xindex>
    %65 = arith.addi %64, %42 : tensor<256xindex>
    %66 = arith.addi %65, %32 : tensor<256xindex>
    %67 = tt.addptr %arg1, %66 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
    %68 = tt.load %67 mask %63 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
    %69 = tt.splat %c2 : index -> tensor<256xindex>
    %70 = arith.muli %25, %69 : tensor<256xindex>
    affine.for %arg6 = 0 to 2 {
      %71 = arith.muli %arg6, %15 : index
      %72 = tt.make_range 0 to 2 : tensor<2xindex>
      %73 = tt.expand_dims %72, 0 : tensor<2xindex> -> tensor<1x2xindex>
      %74 = tt.broadcast %73 : tensor<1x2xindex> -> tensor<256x2xindex>
      %75 = tt.expand_dims %56, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %76 = tt.broadcast %75 : tensor<256x1xindex> -> tensor<256x2xindex>
      %77 = arith.addi %74, %76 : tensor<256x2xindex>
      %78 = tt.expand_dims %49, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %79 = tt.broadcast %78 : tensor<256x1xindex> -> tensor<256x2xindex>
      %80 = arith.addi %77, %79 : tensor<256x2xindex>
      %81 = tt.expand_dims %40, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %82 = tt.broadcast %81 : tensor<256x1xindex> -> tensor<256x2xindex>
      %83 = arith.addi %80, %82 : tensor<256x2xindex>
      %84 = tt.expand_dims %70, 1 : tensor<256xindex> -> tensor<256x1xindex>
      %85 = tt.broadcast %84 : tensor<256x1xindex> -> tensor<256x2xindex>
      %86 = arith.addi %83, %85 : tensor<256x2xindex>
      %87 = tt.splat %71 : index -> tensor<256x2xindex>
      %88 = arith.addi %86, %87 : tensor<256x2xindex>
      %89 = tt.addptr %arg0, %88 : !tt.ptr<f32>, tensor<256x2xindex> -> tensor<256x2x!tt.ptr<f32>>
      %90 = tt.expand_dims %68, 1 : tensor<256xf32> -> tensor<256x1xf32>
      %91 = tt.broadcast %90 : tensor<256x1xf32> -> tensor<256x2xf32>
      %92 = tt.expand_dims %63, 1 : tensor<256xi1> -> tensor<256x1xi1>
      %93 = tt.broadcast %92 : tensor<256x1xi1> -> tensor<256x2xi1>
      tt.store %89, %91 mask %93 : tensor<256x2xi1> : tensor<256x2x!tt.ptr<f32>>, tensor<256x2xf32>
    }
    return
  }
  func.func @_Z8ceil_divImiET_S0_T0_(%arg0: i64, %arg1: i32) -> i64 attributes {llvm.linkage = #llvm.linkage<linkonce_odr>} {
    %c-1_i64 = arith.constant -1 : i64
    %0 = arith.extsi %arg1 : i32 to i64
    %1 = arith.addi %arg0, %0 : i64
    %2 = arith.addi %1, %c-1_i64 : i64
    %3 = arith.divsi %2, %0 : i64
    return %3 : i64
  }
}
