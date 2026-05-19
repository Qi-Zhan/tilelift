module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_silu_backward3(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %c4_i64 = arith.constant 4 : i64
    %0 = arith.divsi %arg3, %c4_i64 : i64
    %1 = arith.addi %0, %c255_i64 : i64
    %2 = arith.divsi %1, %c256_i64 : i64
    %3 = arith.trunci %2 : i64 to i32
    %4 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%4)) {
      %5 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_silu_backward3_block(%5, %6, %7, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_silu_backward3_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_silu_backward3} {
    %c4 = arith.constant 4 : index
    %c256 = arith.constant 256 : index
    %c255 = arith.constant 255 : index
    %c-256 = arith.constant -256 : index
    %c-4 = arith.constant -4 : index
    %c-1 = arith.constant -1 : index
    %c4_i64 = arith.constant 4 : i64
    %c256_i64 = arith.constant 256 : i64
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant 1.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.divsi %arg3, %c4_i64 : i64
    %3 = arith.index_cast %2 : i64 to index
    %4 = arith.index_cast %arg3 : i64 to index
    %5 = arith.extui %0 : i32 to i64
    %6 = arith.muli %5, %c256_i64 : i64
    %7 = tt.make_range 0 to 256 : tensor<256xindex>
    %8 = arith.index_cast %7 : tensor<256xindex> to tensor<256xi32>
    %9 = arith.extui %8 : tensor<256xi32> to tensor<256xi64>
    %10 = tt.splat %6 : i64 -> tensor<256xi64>
    %11 = arith.addi %10, %9 : tensor<256xi64>
    %12 = tt.splat %3 : index -> tensor<256xindex>
    %13 = tt.splat %1 : index -> tensor<256xindex>
    %14 = tt.mask "(d0)[s0, s1] : (-d0 - s1 * 256 + s0 - 1 >= 0)"(%7, %12, %13) : (tensor<256xindex>, tensor<256xindex>, tensor<256xindex>) -> tensor<256xi1>
    %15 = arith.index_cast %11 : tensor<256xi64> to tensor<256xindex>
    %16 = arith.index_cast %15 : tensor<256xindex> to tensor<256xi32>
    %17 = tt.splat %c4_i32 : i32 -> tensor<256xi32>
    %18 = arith.muli %16, %17 : tensor<256xi32>
    %19 = tt.splat %cst : f32 -> tensor<256xf32>
    %20 = tt.expand_dims %18, 1 : tensor<256xi32> -> tensor<256x1xi32>
    %21 = tt.broadcast %20 : tensor<256x1xi32> -> tensor<256x4xi32>
    %22 = tt.make_range 0 to 4 : tensor<4xi32>
    %23 = tt.expand_dims %22, 0 : tensor<4xi32> -> tensor<1x4xi32>
    %24 = tt.broadcast %23 : tensor<1x4xi32> -> tensor<256x4xi32>
    %25 = arith.addi %21, %24 : tensor<256x4xi32>
    %26 = tt.addptr %arg0, %25 : !tt.ptr<f32>, tensor<256x4xi32> -> tensor<256x4x!tt.ptr<f32>>
    %27 = tt.expand_dims %14, 1 : tensor<256xi1> -> tensor<256x1xi1>
    %28 = tt.broadcast %27 : tensor<256x1xi1> -> tensor<256x4xi1>
    %29 = tt.load %26 mask %28 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
    %30 = tt.expand_dims %19, 1 : tensor<256xf32> -> tensor<256x1xf32>
    %31 = tt.broadcast %30 : tensor<256x1xf32> -> tensor<256x4xf32>
    %32 = tt.addptr %arg1, %25 : !tt.ptr<f32>, tensor<256x4xi32> -> tensor<256x4x!tt.ptr<f32>>
    %33 = tt.load %32 mask %28 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>> -> tensor<256x4xf32>
    %34 = arith.negf %33 : tensor<256x4xf32>
    %35 = math.exp %34 : tensor<256x4xf32>
    %36 = arith.addf %35, %31 : tensor<256x4xf32>
    %37 = arith.divf %31, %36 : tensor<256x4xf32>
    %38 = arith.subf %31, %37 : tensor<256x4xf32>
    %39 = arith.mulf %33, %38 : tensor<256x4xf32>
    %40 = arith.addf %39, %31 : tensor<256x4xf32>
    %41 = arith.mulf %37, %40 : tensor<256x4xf32>
    %42 = arith.mulf %29, %41 : tensor<256x4xf32>
    %43 = tt.addptr %arg2, %25 : !tt.ptr<f32>, tensor<256x4xi32> -> tensor<256x4x!tt.ptr<f32>>
    tt.store %43, %42 mask %28 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
    affine.for %arg4 = 0 to 1 {
      %44 = tt.splat %c-1 : index -> tensor<256xindex>
      %45 = arith.muli %7, %44 : tensor<256xindex>
      %46 = tt.splat %4 : index -> tensor<256xindex>
      %47 = arith.addi %45, %46 : tensor<256xindex>
      %48 = arith.muli %3, %c-4 : index
      %49 = tt.splat %48 : index -> tensor<256xindex>
      %50 = arith.addi %47, %49 : tensor<256xindex>
      %51 = arith.muli %1, %c-256 : index
      %52 = tt.splat %51 : index -> tensor<256xindex>
      %53 = arith.addi %50, %52 : tensor<256xindex>
      %54 = tt.splat %c255 : index -> tensor<256xindex>
      %55 = arith.addi %53, %54 : tensor<256xindex>
      %56 = tt.splat %c256 : index -> tensor<256xindex>
      %57 = arith.divsi %55, %56 : tensor<256xindex>
      %58 = tt.splat %arg4 : index -> tensor<256xindex>
      %59 = arith.cmpi slt, %58, %57 : tensor<256xindex>
      %60 = arith.muli %arg4, %c256 : index
      %61 = tt.splat %60 : index -> tensor<256xindex>
      %62 = arith.addi %61, %7 : tensor<256xindex>
      %63 = arith.muli %3, %c4 : index
      %64 = tt.splat %63 : index -> tensor<256xindex>
      %65 = arith.addi %62, %64 : tensor<256xindex>
      %66 = arith.muli %1, %c256 : index
      %67 = tt.splat %66 : index -> tensor<256xindex>
      %68 = arith.addi %65, %67 : tensor<256xindex>
      %69 = tt.addptr %arg1, %68 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %70 = tt.load %69 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %71 = arith.negf %70 : tensor<256xf32>
      %72 = math.exp %71 : tensor<256xf32>
      %73 = arith.addf %72, %19 : tensor<256xf32>
      %74 = arith.divf %19, %73 : tensor<256xf32>
      %75 = arith.subf %19, %74 : tensor<256xf32>
      %76 = arith.mulf %70, %75 : tensor<256xf32>
      %77 = arith.addf %76, %19 : tensor<256xf32>
      %78 = arith.mulf %74, %77 : tensor<256xf32>
      %79 = tt.addptr %arg0, %68 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %80 = tt.load %79 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %81 = arith.mulf %80, %78 : tensor<256xf32>
      %82 = tt.addptr %arg2, %68 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      tt.store %82, %81 mask %59 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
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
