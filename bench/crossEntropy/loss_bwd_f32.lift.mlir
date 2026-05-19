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
    %c8732 = arith.constant 8732 : index
    %c8731 = arith.constant 8731 : index
    %c64 = arith.constant 64 : index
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
    %10 = arith.muli %1, %c64 : index
    %11 = tt.splat %10 : index -> tensor<64xindex>
    %12 = arith.addi %6, %11 : tensor<64xindex>
    %13 = tt.splat %c8731 : index -> tensor<64xindex>
    %14 = arith.cmpi sle, %12, %13 : tensor<64xindex>
    %15 = arith.muli %3, %c8732 : index
    %16 = tt.splat %15 : index -> tensor<64xindex>
    %17 = arith.addi %6, %16 : tensor<64xindex>
    %18 = arith.addi %17, %11 : tensor<64xindex>
    %19 = tt.addptr %arg3, %18 : !tt.ptr<i64>, tensor<64xindex> -> tensor<64x!tt.ptr<i64>>
    %20 = tt.load %19 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<i64>> -> tensor<64xi64>
    %21 = arith.trunci %20 : tensor<64xi64> to tensor<64xi32>
    %22 = tt.splat %c8732_i32 : i32 -> tensor<64xi32>
    %23 = arith.muli %21, %22 : tensor<64xi32>
    %24 = tt.splat %5 : i32 -> tensor<64xi32>
    %25 = arith.addi %24, %23 : tensor<64xi32>
    %26 = arith.addi %25, %9 : tensor<64xi32>
    %27 = tt.addptr %arg5, %18 : !tt.ptr<i64>, tensor<64xindex> -> tensor<64x!tt.ptr<i64>>
    %28 = tt.load %27 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<i64>> -> tensor<64xi64>
    %29 = tt.splat %c0_i64 : i64 -> tensor<64xi64>
    %30 = arith.cmpi ne, %28, %29 : tensor<64xi64>
    %31 = arith.andi %14, %30 : tensor<64xi1>
    %32 = tt.addptr %arg1, %18 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %33 = tt.load %32 mask %31 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %34 = tt.addptr %arg2, %18 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %35 = tt.load %34 mask %31 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %36 = arith.addf %33, %35 : tensor<64xf32>
    %37 = arith.negf %36 : tensor<64xf32>
    %38 = tt.splat %true : i1 -> tensor<64xi1>
    %39 = arith.xori %30, %38 : tensor<64xi1>
    %40 = arith.andi %14, %39 : tensor<64xi1>
    %41 = tt.load %32 mask %40 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %42 = arith.negf %41 : tensor<64xf32>
    %43 = arith.select %30, %37, %42 : tensor<64xi1>, tensor<64xf32>
    %44 = tt.addptr %arg4, %18 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %45 = tt.load %44 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %46 = arith.mulf %43, %45 : tensor<64xf32>
    %47 = arith.index_cast %26 : tensor<64xi32> to tensor<64xindex>
    %48 = tt.addptr %arg0, %47 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
    %49 = tt.load %48 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
    %50 = arith.mulf %46, %49 : tensor<64xf32>
    affine.for %arg7 = 0 to 81 {
      %51 = arith.index_cast %arg7 : index to i32
      %52 = arith.muli %3, %c707292 : index
      %53 = tt.splat %52 : index -> tensor<64xindex>
      %54 = arith.addi %6, %53 : tensor<64xindex>
      %55 = arith.addi %54, %11 : tensor<64xindex>
      %56 = arith.muli %arg7, %c8732 : index
      %57 = tt.splat %56 : index -> tensor<64xindex>
      %58 = arith.addi %55, %57 : tensor<64xindex>
      %59 = tt.addptr %arg0, %58 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      %60 = tt.load %59 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f32>> -> tensor<64xf32>
      %61 = math.exp %60 {tilelift.fast_math} : tensor<64xf32>
      %62 = arith.mulf %61, %50 : tensor<64xf32>
      %63 = tt.splat %51 : i32 -> tensor<64xi32>
      %64 = arith.cmpi eq, %63, %21 : tensor<64xi32>
      %65 = arith.subf %46, %62 : tensor<64xf32>
      %66 = arith.negf %62 : tensor<64xf32>
      %67 = arith.select %64, %65, %66 : tensor<64xi1>, tensor<64xf32>
      %68 = tt.addptr %arg6, %58 : !tt.ptr<f32>, tensor<64xindex> -> tensor<64x!tt.ptr<f32>>
      tt.store %68, %67 mask %14 : tensor<64xi1> : tensor<64x!tt.ptr<f32>>, tensor<64xf32>
    }
    return
  }
}
