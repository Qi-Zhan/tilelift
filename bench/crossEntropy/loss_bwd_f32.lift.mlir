module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_cross_entropy_loss_bwd_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xi64>, %arg4: memref<?xf32>, %arg5: memref<?xi64>, %arg6: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    affine.parallel (%arg7, %arg8) = (0, 0) to (137, 128) {
      %0 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %1 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 3 : i32} : <i64>
      %4 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      %5 = tt.make_ptr {tile.source_arg = 5 : i32} : <i64>
      %6 = tt.make_ptr {tile.source_arg = 6 : i32} : <f32>
      func.call @launch_hecbench_master_cross_entropy_loss_bwd_f32_block(%0, %1, %2, %3, %4, %5, %6) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<i64>, !tt.ptr<f32>, !tt.ptr<i64>, !tt.ptr<f32>) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_cross_entropy_loss_bwd_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<i64>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<i64>, %arg6: !tt.ptr<f32>) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 64>, tile.block_threads = 64 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_cross_entropy_loss_bwd_f32} {
    %c707292 = arith.constant 707292 : index
    %true = arith.constant true
    %c64 = arith.constant 64 : index
    %c8732 = arith.constant 8732 : index
    %c707292_i32 = arith.constant 707292 : i32
    %c0_i64 = arith.constant 0 : i64
    %c8732_i32 = arith.constant 8732 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %0, %c64_i32 : i32
    %5 = arith.muli %2, %c707292_i32 : i32
    %6 = tt.make_range 0 to 64 : tensor<64xindex>
    %7 = arith.index_cast %6 : tensor<64xindex> to tensor<64xi32>
    %8 = tt.splat %4 : i32 -> tensor<64xi32>
    %9 = arith.addi %8, %7 : tensor<64xi32>
    %10 = tt.splat %1 : index -> tensor<64xindex>
    %11 = tt.mask "(d0)[s0] : (-d0 - s0 * 64 + 8731 >= 0)"(%6, %10) : (tensor<64xindex>, tensor<64xindex>) -> tensor<64xi1>
    %12 = arith.muli %3, %c8732 : index
    %13 = tt.splat %12 : index -> tensor<64xindex>
    %14 = arith.addi %6, %13 : tensor<64xindex>
    %15 = arith.muli %1, %c64 : index
    %16 = tt.splat %15 : index -> tensor<64xindex>
    %17 = arith.addi %14, %16 : tensor<64xindex>
    %18 = tt.addptr %arg3, %17 : !tt.ptr<i64>, tensor<64xindex> -> tensor<64x!tt.ptr<i64>>
    %19 = tt.load %18 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<i64>> -> tensor<64xi64>
    %20 = arith.trunci %19 : tensor<64xi64> to tensor<64xi32>
    %21 = tt.splat %c8732_i32 : i32 -> tensor<64xi32>
    %22 = arith.muli %20, %21 : tensor<64xi32>
    %23 = tt.splat %5 : i32 -> tensor<64xi32>
    %24 = arith.addi %23, %22 : tensor<64xi32>
    %25 = arith.addi %24, %9 : tensor<64xi32>
    %26 = tt.addptr %arg5, %17 : !tt.ptr<i64>, tensor<64xindex> -> tensor<64x!tt.ptr<i64>>
    %27 = tt.load %26 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<i64>> -> tensor<64xi64>
    %28 = tt.splat %c0_i64 : i64 -> tensor<64xi64>
    %29 = arith.cmpi ne, %27, %28 : tensor<64xi64>
    %30 = arith.andi %11, %29 : tensor<64xi1>
    %31 = tt.addptr %arg1, %17 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %32 = tt.load %31 mask %30 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %33 = tt.addptr %arg2, %17 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %34 = tt.load %33 mask %30 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %35 = arith.addf %32, %34 : tensor<64xf32>
    %36 = arith.negf %35 : tensor<64xf32>
    %37 = tt.splat %true : i1 -> tensor<64xi1>
    %38 = arith.xori %29, %37 : tensor<64xi1>
    %39 = arith.andi %11, %38 : tensor<64xi1>
    %40 = tt.load %31 mask %39 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %41 = arith.negf %40 : tensor<64xf32>
    %42 = arith.select %29, %36, %41 : tensor<64xi1>, tensor<64xf32>
    %43 = tt.addptr %arg4, %17 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %44 = tt.load %43 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %45 = arith.mulf %42, %44 : tensor<64xf32>
    %46 = arith.index_cast %25 : tensor<64xi32> to tensor<64xindex>
    %47 = tt.addptr %arg0, %46 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %48 = tt.load %47 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %49 = arith.mulf %45, %48 : tensor<64xf32>
    affine.for %arg7 = 0 to 81 {
      %50 = arith.index_cast %arg7 : index to i32
      %51 = arith.muli %arg7, %c8732 : index
      %52 = tt.splat %51 : index -> tensor<64xindex>
      %53 = arith.addi %6, %52 : tensor<64xindex>
      %54 = arith.muli %3, %c707292 : index
      %55 = tt.splat %54 : index -> tensor<64xindex>
      %56 = arith.addi %53, %55 : tensor<64xindex>
      %57 = arith.addi %56, %16 : tensor<64xindex>
      %58 = tt.addptr %arg0, %57 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %59 = tt.load %58 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
      %60 = math.exp %59 {tilelift.fast_math} : tensor<64xf32>
      %61 = arith.mulf %60, %49 : tensor<64xf32>
      %62 = tt.splat %50 : i32 -> tensor<64xi32>
      %63 = arith.cmpi eq, %62, %20 : tensor<64xi32>
      %64 = arith.subf %45, %61 : tensor<64xf32>
      %65 = arith.negf %61 : tensor<64xf32>
      %66 = arith.select %63, %64, %65 : tensor<64xi1>, tensor<64xf32>
      %67 = tt.addptr %arg6, %57 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      tt.store %67, %66 mask %11 : tensor<64xi1> : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    }
    return
  }
}
