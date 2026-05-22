module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_tensorT_transpose(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xi32>, %arg5: memref<?xi32>, %arg6: memref<?xi32>, %arg7: memref<?xf64>, %arg8: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    affine.parallel (%arg9) = (0) to (34200) {
      %0 = tt.make_ptr {tile.source_arg = 0 : i32} : <i32>
      %1 = tt.make_ptr {tile.source_arg = 1 : i32} : <i32>
      %2 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 4 : i32} : <i32>
      %5 = tt.make_ptr {tile.source_arg = 5 : i32} : <i32>
      %6 = tt.make_ptr {tile.source_arg = 6 : i32} : <i32>
      %7 = tt.make_ptr {tile.source_arg = 7 : i32} : <f64>
      %8 = tt.make_ptr {tile.source_arg = 8 : i32} : <f64>
      func.call @launch_hecbench_master_tensorT_transpose_block(%0, %1, %2, %3, %4, %5, %6, %7, %8) : (!tt.ptr<i32>, !tt.ptr<i32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<i32>, !tt.ptr<i32>, !tt.ptr<i32>, !tt.ptr<f64>, !tt.ptr<f64>) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_tensorT_transpose_block(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<i32>, %arg5: !tt.ptr<i32>, %arg6: !tt.ptr<i32>, %arg7: !tt.ptr<f64>, %arg8: !tt.ptr<f64>) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_tensorT_transpose} {
    %c23 = arith.constant 23 : index
    %c0 = arith.constant 0 : index
    %c5863_i32 = arith.constant 5863 : i32
    %c34200 = arith.constant 34200 : index
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    %c5863 = arith.constant 5863 : index
    %c3 = arith.constant 3 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_ptr {tile.alloc_shape = array<i64: 5900>, tile.alloca, tile.ptr_id = 0 : i64} : <f64>
    scf.for %arg9 = %1 to %c34200 step %c34200 {
      %3 = tt.make_range 0 to 256 : tensor<256xindex>
      %4 = arith.subi %arg9, %1 : index
      %5 = arith.divui %4, %c34200 : index
      %6 = arith.muli %5, %c34200 : index
      %7 = arith.addi %1, %6 : index
      %8 = arith.index_cast %7 : index to i32
      %9 = arith.muli %8, %c5863_i32 : i32
      scf.for %arg10 = %c0 to %c23 step %c1 {
        %13 = arith.muli %arg10, %c256 : index
        %14 = tt.splat %13 : index -> tensor<256xindex>
        %15 = arith.addi %3, %14 : tensor<256xindex>
        %16 = tt.splat %c5863 : index -> tensor<256xindex>
        %17 = arith.cmpi slt, %15, %16 : tensor<256xindex>
        %18 = tt.splat %c256 : index -> tensor<256xindex>
        %19 = arith.divui %14, %18 : tensor<256xindex>
        %20 = arith.muli %19, %18 : tensor<256xindex>
        %21 = arith.addi %3, %20 : tensor<256xindex>
        %22 = arith.index_cast %21 : tensor<256xindex> to tensor<256xi32>
        %23 = tt.splat %9 : i32 -> tensor<256xi32>
        %24 = arith.addi %22, %23 : tensor<256xi32>
        %25 = arith.index_cast %24 : tensor<256xi32> to tensor<256xindex>
        %26 = tt.addptr %arg7, %25 : !tt.ptr<f64>, tensor<256xindex> -> tensor<256x!tt.ptr<f64>>
        %27 = tt.load %26 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f64>> -> tensor<256xf64>
        %28 = tt.addptr %2, %21 : !tt.ptr<f64>, tensor<256xindex> -> tensor<256x!tt.ptr<f64>>
        tt.store %28, %27 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f64>>, tensor<256xf64>
      }
      %10 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
      %11 = tt.splat %8 : i32 -> tensor<256xi32>
      %12:2 = scf.for %arg10 = %c0 to %c3 step %c1 iter_args(%arg11 = %10, %arg12 = %11) -> (tensor<256xi32>, tensor<256xi32>) {
        %13 = arith.sitofp %arg12 : tensor<256xi32> to tensor<256xf32>
        %14 = tt.addptr %arg2, %arg10 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %15 = tt.load %14 : !tt.ptr<f32> -> f32
        %16 = tt.splat %15 : f32 -> tensor<256xf32>
        %17 = arith.mulf %13, %16 : tensor<256xf32>
        %18 = arith.fptosi %17 : tensor<256xf32> to tensor<256xi32>
        %19 = tt.addptr %arg4, %arg10 : !tt.ptr<i32>, index -> !tt.ptr<i32>
        %20 = tt.load %19 : !tt.ptr<i32> -> i32
        %21 = tt.addptr %arg0, %arg10 : !tt.ptr<i32>, index -> !tt.ptr<i32>
        %22 = tt.load %21 : !tt.ptr<i32> -> i32
        %23 = tt.splat %22 : i32 -> tensor<256xi32>
        %24 = arith.muli %18, %23 : tensor<256xi32>
        %25 = arith.subi %arg12, %24 : tensor<256xi32>
        %26 = tt.splat %20 : i32 -> tensor<256xi32>
        %27 = arith.muli %26, %25 : tensor<256xi32>
        %28 = arith.addi %arg11, %27 : tensor<256xi32>
        scf.yield %28, %18 : tensor<256xi32>, tensor<256xi32>
      }
      scf.for %arg10 = %c0 to %c23 step %c1 {
        %13 = arith.muli %arg10, %c256 : index
        %14 = tt.splat %13 : index -> tensor<256xindex>
        %15 = arith.addi %3, %14 : tensor<256xindex>
        %16 = tt.splat %c5863 : index -> tensor<256xindex>
        %17 = arith.cmpi slt, %15, %16 : tensor<256xindex>
        %18 = tt.splat %c256 : index -> tensor<256xindex>
        %19 = arith.divui %14, %18 : tensor<256xindex>
        %20 = arith.muli %19, %18 : tensor<256xindex>
        %21 = arith.addi %3, %20 : tensor<256xindex>
        %22 = arith.index_cast %21 : tensor<256xindex> to tensor<256xi32>
        %23:3 = scf.for %arg11 = %c0 to %c3 step %c1 iter_args(%arg12 = %10, %arg13 = %10, %arg14 = %22) -> (tensor<256xi32>, tensor<256xi32>, tensor<256xi32>) {
          %30 = arith.sitofp %arg14 : tensor<256xi32> to tensor<256xf32>
          %31 = tt.addptr %arg3, %arg11 : !tt.ptr<f32>, index -> !tt.ptr<f32>
          %32 = tt.splat %31 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
          %33 = tt.load %32 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
          %34 = arith.mulf %30, %33 : tensor<256xf32>
          %35 = arith.fptosi %34 : tensor<256xf32> to tensor<256xi32>
          %36 = tt.addptr %arg1, %arg11 : !tt.ptr<i32>, index -> !tt.ptr<i32>
          %37 = tt.splat %36 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
          %38 = tt.load %37 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<i32>> -> tensor<256xi32>
          %39 = arith.muli %35, %38 : tensor<256xi32>
          %40 = arith.subi %arg14, %39 : tensor<256xi32>
          %41 = tt.addptr %arg6, %arg11 : !tt.ptr<i32>, index -> !tt.ptr<i32>
          %42 = tt.splat %41 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
          %43 = tt.load %42 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<i32>> -> tensor<256xi32>
          %44 = arith.muli %43, %40 : tensor<256xi32>
          %45 = arith.addi %arg13, %44 : tensor<256xi32>
          %46 = tt.addptr %arg5, %arg11 : !tt.ptr<i32>, index -> !tt.ptr<i32>
          %47 = tt.splat %46 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>>
          %48 = tt.load %47 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<i32>> -> tensor<256xi32>
          %49 = arith.muli %48, %40 : tensor<256xi32>
          %50 = arith.addi %arg12, %49 : tensor<256xi32>
          %51 = arith.select %17, %50, %arg12 : tensor<256xi1>, tensor<256xi32>
          %52 = arith.select %17, %45, %arg13 : tensor<256xi1>, tensor<256xi32>
          %53 = arith.select %17, %35, %arg14 : tensor<256xi1>, tensor<256xi32>
          scf.yield %51, %52, %53 : tensor<256xi32>, tensor<256xi32>, tensor<256xi32>
        }
        %24 = arith.addi %12#0, %23#1 : tensor<256xi32>
        %25 = arith.index_cast %24 : tensor<256xi32> to tensor<256xindex>
        %26 = arith.index_cast %23#0 : tensor<256xi32> to tensor<256xindex>
        %27 = tt.addptr %2, %26 : !tt.ptr<f64>, tensor<256xindex> -> tensor<256x!tt.ptr<f64>>
        %28 = tt.load %27 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f64>> -> tensor<256xf64>
        %29 = tt.addptr %arg8, %25 : !tt.ptr<f64>, tensor<256xindex> -> tensor<256x!tt.ptr<f64>>
        tt.store %29, %28 mask %17 : tensor<256xi1> : tensor<256x!tt.ptr<f64>>, tensor<256xf64>
      }
    }
    return
  }
}
