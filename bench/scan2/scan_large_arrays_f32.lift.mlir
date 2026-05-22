module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_scan2_scan_large_arrays_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = arith.divui %arg2, %arg3 : i32
    %1 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 4 : i32} : <f32>
      func.call @launch_hecbench_master_scan2_scan_large_arrays_f32_block(%2, %3, %arg2, %arg3, %4) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32, !tt.ptr<f32>) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_scan2_scan_large_arrays_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32, %arg4: !tt.ptr<f32>) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hecbench_master_scan2_scan_large_arrays_f32} {
    %c-1 = arith.constant -1 : index
    %true = arith.constant true
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c2_i32 = arith.constant 2 : i32
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.divui %arg3, %c2_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    %5 = tt.make_ptr {tile.alloc_shape = array<i64: 256>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 1 : i64} : <i32>
    %7 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %8 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 3 : i64} : <f32>
    %9 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %10 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 5 : i64} : <f32>
    %11 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 6 : i64} : <i32>
    %12 = tt.make_range 0 to 128 : tensor<128xindex>
    %13 = tt.splat %3 : index -> tensor<128xindex>
    %14 = arith.cmpi slt, %12, %13 : tensor<128xindex>
    %15 = tt.splat %c2 : index -> tensor<128xindex>
    %16 = arith.muli %12, %15 : tensor<128xindex>
    %17 = arith.muli %1, %3 : index
    %18 = arith.muli %17, %c2 : index
    %19 = tt.splat %18 : index -> tensor<128xindex>
    %20 = arith.addi %16, %19 : tensor<128xindex>
    %21 = tt.addptr %5, %16 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %22 = tt.expand_dims %20, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %23 = tt.broadcast %22 : tensor<128x1xindex> -> tensor<128x2xindex>
    %24 = tt.make_range 0 to 2 : tensor<2xindex>
    %25 = tt.expand_dims %24, 0 : tensor<2xindex> -> tensor<1x2xindex>
    %26 = tt.broadcast %25 : tensor<1x2xindex> -> tensor<128x2xindex>
    %27 = arith.addi %23, %26 : tensor<128x2xindex>
    %28 = tt.addptr %arg1, %27 : !tt.ptr<f32>, tensor<128x2xindex> -> tensor<128x2x!tt.ptr<f32>>
    %29 = tt.expand_dims %14, 1 : tensor<128xi1> -> tensor<128x1xi1>
    %30 = tt.broadcast %29 : tensor<128x1xi1> -> tensor<128x2xi1>
    %31 = tt.load %28 mask %30 : tensor<128x2xi1> : tensor<128x2x!tt.ptr<f32>> -> tensor<128x2xf32>
    %32 = tt.expand_dims %16, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %33 = tt.broadcast %32 : tensor<128x1xindex> -> tensor<128x2xindex>
    %34 = arith.addi %33, %26 : tensor<128x2xindex>
    %35 = tt.addptr %5, %34 : !tt.ptr<f32>, tensor<128x2xindex> -> tensor<128x2x!tt.ptr<f32>>
    tt.store %35, %31 mask %30 : tensor<128x2xi1> : tensor<128x2x!tt.ptr<f32>>, tensor<128x2xf32>
    %36 = tt.splat %c1 : index -> tensor<128xindex>
    %37 = arith.addi %20, %36 : tensor<128xindex>
    %38 = arith.addi %16, %36 : tensor<128xindex>
    %39 = tt.addptr %5, %38 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %40 = tt.addptr %5, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %41 = tt.splat %40 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %42 = tt.load %41 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %43 = tt.addptr %5, %c1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %44 = tt.splat %43 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %45 = tt.load %44 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %46 = arith.addf %42, %45 : tensor<128xf32>
    %47 = tt.addptr %6, %12 : !tt.ptr<i32>, tensor<128xindex> -> tensor<128x!tt.ptr<i32>>
    %48 = tt.splat %c1_i32 : i32 -> tensor<128xi32>
    tt.store %47, %48 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    %49 = tt.addptr %7, %12 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %49, %46 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %50 = tt.addptr %8, %12 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %50, %42 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %51 = tt.make_ptr {tile.alloc_shape = array<i64>, tile.alloca, tile.ptr_id = 7 : i64} : <i1>
    scf.while : () -> () {
      %73 = tt.load %47 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<i32>> -> tensor<128xi32>
      %74 = tt.load %49 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %75 = tt.load %50 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %76 = tt.splat %arg3 : i32 -> tensor<128xi32>
      %77 = arith.cmpi ult, %73, %76 : tensor<128xi32>
      %78 = tt.splat %c0 : index -> tensor<128xindex>
      %79 = arith.cmpi eq, %12, %78 : tensor<128xindex>
      %80 = arith.andi %14, %79 : tensor<128xi1>
      %81 = tt.addptr %51, %c0 : !tt.ptr<i1>, index -> !tt.ptr<i1>
      %82 = tt.splat %81 : !tt.ptr<i1> -> tensor<128x!tt.ptr<i1>>
      tt.store %82, %77 mask %80 : tensor<128xi1> : tensor<128x!tt.ptr<i1>>, tensor<128xi1>
      %83 = tt.addptr %11, %12 : !tt.ptr<i32>, tensor<128xindex> -> tensor<128x!tt.ptr<i32>>
      tt.store %83, %73 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
      %84 = tt.addptr %10, %12 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      tt.store %84, %74 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      %85 = tt.addptr %9, %12 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      tt.store %85, %75 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      %86 = tt.load %81 : !tt.ptr<i1> -> i1
      scf.condition(%86)
    } do {
      %73 = arith.index_cast %12 : tensor<128xindex> to tensor<128xi32>
      %74 = tt.splat %c2_i32 : i32 -> tensor<128xi32>
      %75 = arith.muli %73, %74 : tensor<128xi32>
      %76 = arith.addi %75, %48 : tensor<128xi32>
      %77 = tt.addptr %11, %12 : !tt.ptr<i32>, tensor<128xindex> -> tensor<128x!tt.ptr<i32>>
      %78 = tt.load %77 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<i32>> -> tensor<128xi32>
      %79 = tt.addptr %10, %12 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %80 = tt.load %79 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %81 = tt.addptr %9, %12 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %82 = tt.load %81 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %83 = arith.cmpi sge, %75, %78 : tensor<128xi32>
      %84 = arith.andi %14, %83 : tensor<128xi1>
      %85 = arith.subi %75, %78 : tensor<128xi32>
      %86 = arith.index_cast %85 : tensor<128xi32> to tensor<128xindex>
      %87 = tt.addptr %5, %86 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %88 = tt.load %87 mask %84 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %89 = tt.load %21 mask %84 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %90 = arith.addf %88, %89 : tensor<128xf32>
      %91 = arith.subi %76, %78 : tensor<128xi32>
      %92 = arith.index_cast %91 : tensor<128xi32> to tensor<128xindex>
      %93 = tt.addptr %5, %92 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %94 = tt.load %93 mask %84 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %95 = tt.load %39 mask %84 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %96 = arith.addf %94, %95 : tensor<128xf32>
      %97 = arith.select %83, %96, %80 : tensor<128xi1>, tensor<128xf32>
      %98 = arith.select %83, %90, %82 : tensor<128xi1>, tensor<128xf32>
      tt.store %21, %98 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      tt.store %39, %97 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      %99 = arith.muli %78, %74 : tensor<128xi32>
      tt.store %47, %99 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
      tt.store %49, %97 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      tt.store %50, %98 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      scf.yield
    }
    %52 = arith.addi %4, %c-1 : index
    %53 = tt.addptr %5, %52 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %54 = tt.splat %53 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %55 = tt.load %54 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %56 = tt.addptr %arg4, %1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %57 = tt.splat %56 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    tt.store %57, %55 mask %14 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %58 = tt.splat %c0 : index -> tensor<128xindex>
    %59 = arith.cmpi eq, %58, %12 : tensor<128xindex>
    %60 = arith.andi %14, %59 : tensor<128xi1>
    %61 = tt.addptr %arg0, %20 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %62 = tt.splat %cst : f32 -> tensor<128xf32>
    tt.store %61, %62 mask %60 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %63 = tt.load %21 mask %60 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %64 = tt.addptr %arg0, %37 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %64, %63 mask %60 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %65 = tt.splat %true : i1 -> tensor<128xi1>
    %66 = arith.xori %59, %65 : tensor<128xi1>
    %67 = arith.andi %14, %66 : tensor<128xi1>
    %68 = tt.splat %c-1 : index -> tensor<128xindex>
    %69 = arith.addi %16, %68 : tensor<128xindex>
    %70 = tt.addptr %5, %69 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %71 = tt.load %70 mask %67 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    tt.store %61, %71 mask %67 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %72 = tt.load %21 mask %67 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    tt.store %64, %72 mask %67 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    return
  }
}
