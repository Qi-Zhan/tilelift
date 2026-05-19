module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_silu_forward2(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %c4_i64 = arith.constant 4 : i64
    %0 = arith.divsi %arg2, %c4_i64 : i64
    %1 = arith.addi %0, %c255_i64 : i64
    %2 = arith.divsi %1, %c256_i64 : i64
    %3 = arith.trunci %2 : i64 to i32
    %4 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg3) = (0) to (symbol(%4)) {
      %5 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @launch_hecbench_master_silu_forward2_block(%5, %6, %arg2) : (!tt.ptr<f32>, !tt.ptr<f32>, i64) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_silu_forward2_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_silu_forward2} {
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
    %2 = arith.divsi %arg2, %c4_i64 : i64
    %3 = arith.index_cast %2 : i64 to index
    %4 = arith.index_cast %arg2 : i64 to index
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
    %30 = arith.negf %29 : tensor<256x4xf32>
    %31 = math.exp %30 : tensor<256x4xf32>
    %32 = tt.expand_dims %19, 1 : tensor<256xf32> -> tensor<256x1xf32>
    %33 = tt.broadcast %32 : tensor<256x1xf32> -> tensor<256x4xf32>
    %34 = arith.addf %31, %33 : tensor<256x4xf32>
    %35 = arith.divf %29, %34 : tensor<256x4xf32>
    %36 = tt.addptr %arg1, %25 : !tt.ptr<f32>, tensor<256x4xi32> -> tensor<256x4x!tt.ptr<f32>>
    tt.store %36, %35 mask %28 : tensor<256x4xi1> : tensor<256x4x!tt.ptr<f32>>, tensor<256x4xf32>
    affine.for %arg3 = 0 to 1 {
      %37 = tt.splat %c-1 : index -> tensor<256xindex>
      %38 = arith.muli %7, %37 : tensor<256xindex>
      %39 = tt.splat %4 : index -> tensor<256xindex>
      %40 = arith.addi %38, %39 : tensor<256xindex>
      %41 = arith.muli %3, %c-4 : index
      %42 = tt.splat %41 : index -> tensor<256xindex>
      %43 = arith.addi %40, %42 : tensor<256xindex>
      %44 = arith.muli %1, %c-256 : index
      %45 = tt.splat %44 : index -> tensor<256xindex>
      %46 = arith.addi %43, %45 : tensor<256xindex>
      %47 = tt.splat %c255 : index -> tensor<256xindex>
      %48 = arith.addi %46, %47 : tensor<256xindex>
      %49 = tt.splat %c256 : index -> tensor<256xindex>
      %50 = arith.divsi %48, %49 : tensor<256xindex>
      %51 = tt.splat %arg3 : index -> tensor<256xindex>
      %52 = arith.cmpi slt, %51, %50 : tensor<256xindex>
      %53 = arith.muli %arg3, %c256 : index
      %54 = tt.splat %53 : index -> tensor<256xindex>
      %55 = arith.addi %54, %7 : tensor<256xindex>
      %56 = arith.muli %3, %c4 : index
      %57 = tt.splat %56 : index -> tensor<256xindex>
      %58 = arith.addi %55, %57 : tensor<256xindex>
      %59 = arith.muli %1, %c256 : index
      %60 = tt.splat %59 : index -> tensor<256xindex>
      %61 = arith.addi %58, %60 : tensor<256xindex>
      %62 = tt.addptr %arg0, %61 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      %63 = tt.load %62 mask %52 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
      %64 = arith.negf %63 : tensor<256xf32>
      %65 = math.exp %64 : tensor<256xf32>
      %66 = arith.addf %65, %19 : tensor<256xf32>
      %67 = arith.divf %63, %66 : tensor<256xf32>
      %68 = tt.addptr %arg1, %61 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      tt.store %68, %67 mask %52 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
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
