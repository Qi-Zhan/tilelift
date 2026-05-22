module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_scan2_prefix_sum_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %0 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
    %1 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
    call @launch_hecbench_master_scan2_prefix_sum_f32_block(%0, %1, %arg2, %arg3) : (!tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    return
  }
  func.func @launch_hecbench_master_scan2_prefix_sum_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hecbench_master_scan2_prefix_sum_f32} {
    %c-1 = arith.constant -1 : index
    %true = arith.constant true
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c2_i32 = arith.constant 2 : i32
    %0 = arith.divui %arg2, %c2_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_ptr {tile.alloc_shape = array<i64: 256>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %3 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 1 : i64} : <i32>
    %4 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %5 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 3 : i64} : <f32>
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %7 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 5 : i64} : <f32>
    %8 = tt.make_ptr {tile.alloc_shape = array<i64: 128>, tile.alloca, tile.ptr_id = 6 : i64} : <i32>
    %9 = tt.make_range 0 to 128 : tensor<128xindex>
    %10 = tt.splat %1 : index -> tensor<128xindex>
    %11 = arith.cmpi slt, %9, %10 : tensor<128xindex>
    %12 = tt.splat %c2 : index -> tensor<128xindex>
    %13 = arith.muli %9, %12 : tensor<128xindex>
    %14 = tt.addptr %2, %13 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %15 = tt.expand_dims %13, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %16 = tt.broadcast %15 : tensor<128x1xindex> -> tensor<128x2xindex>
    %17 = tt.make_range 0 to 2 : tensor<2xindex>
    %18 = tt.expand_dims %17, 0 : tensor<2xindex> -> tensor<1x2xindex>
    %19 = tt.broadcast %18 : tensor<1x2xindex> -> tensor<128x2xindex>
    %20 = arith.addi %16, %19 : tensor<128x2xindex>
    %21 = tt.addptr %arg1, %20 : !tt.ptr<f32>, tensor<128x2xindex> -> tensor<128x2x!tt.ptr<f32>>
    %22 = tt.expand_dims %11, 1 : tensor<128xi1> -> tensor<128x1xi1>
    %23 = tt.broadcast %22 : tensor<128x1xi1> -> tensor<128x2xi1>
    %24 = tt.load %21 mask %23 : tensor<128x2xi1> : tensor<128x2x!tt.ptr<f32>> -> tensor<128x2xf32>
    %25 = tt.addptr %2, %20 : !tt.ptr<f32>, tensor<128x2xindex> -> tensor<128x2x!tt.ptr<f32>>
    tt.store %25, %24 mask %23 : tensor<128x2xi1> : tensor<128x2x!tt.ptr<f32>>, tensor<128x2xf32>
    %26 = tt.splat %c1 : index -> tensor<128xindex>
    %27 = arith.addi %13, %26 : tensor<128xindex>
    %28 = tt.addptr %2, %27 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %29 = tt.addptr %2, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %30 = tt.splat %29 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %31 = tt.load %30 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %32 = tt.addptr %2, %c1 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %33 = tt.splat %32 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %34 = tt.load %33 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %35 = arith.addf %31, %34 : tensor<128xf32>
    %36 = tt.addptr %3, %9 : !tt.ptr<i32>, tensor<128xindex> -> tensor<128x!tt.ptr<i32>>
    %37 = tt.splat %c1_i32 : i32 -> tensor<128xi32>
    tt.store %36, %37 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    %38 = tt.addptr %4, %9 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %38, %35 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %39 = tt.addptr %5, %9 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %39, %31 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %40 = tt.make_ptr {tile.alloc_shape = array<i64>, tile.alloca, tile.ptr_id = 7 : i64} : <i1>
    scf.while : () -> () {
      %56 = tt.load %36 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<i32>> -> tensor<128xi32>
      %57 = tt.load %38 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %58 = tt.load %39 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %59 = tt.splat %arg3 : i32 -> tensor<128xi32>
      %60 = arith.cmpi ult, %56, %59 : tensor<128xi32>
      %61 = tt.splat %c0 : index -> tensor<128xindex>
      %62 = arith.cmpi eq, %9, %61 : tensor<128xindex>
      %63 = arith.andi %11, %62 : tensor<128xi1>
      %64 = tt.addptr %40, %c0 : !tt.ptr<i1>, index -> !tt.ptr<i1>
      %65 = tt.splat %64 : !tt.ptr<i1> -> tensor<128x!tt.ptr<i1>>
      tt.store %65, %60 mask %63 : tensor<128xi1> : tensor<128x!tt.ptr<i1>>, tensor<128xi1>
      %66 = tt.addptr %8, %9 : !tt.ptr<i32>, tensor<128xindex> -> tensor<128x!tt.ptr<i32>>
      tt.store %66, %56 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
      %67 = tt.addptr %7, %9 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      tt.store %67, %57 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      %68 = tt.addptr %6, %9 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      tt.store %68, %58 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      %69 = tt.load %64 : !tt.ptr<i1> -> i1
      scf.condition(%69)
    } do {
      %56 = arith.index_cast %9 : tensor<128xindex> to tensor<128xi32>
      %57 = tt.splat %c2_i32 : i32 -> tensor<128xi32>
      %58 = arith.muli %56, %57 : tensor<128xi32>
      %59 = arith.addi %58, %37 : tensor<128xi32>
      %60 = tt.addptr %8, %9 : !tt.ptr<i32>, tensor<128xindex> -> tensor<128x!tt.ptr<i32>>
      %61 = tt.load %60 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<i32>> -> tensor<128xi32>
      %62 = tt.addptr %7, %9 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %63 = tt.load %62 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %64 = tt.addptr %6, %9 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %65 = tt.load %64 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %66 = arith.cmpi sge, %58, %61 : tensor<128xi32>
      %67 = arith.andi %11, %66 : tensor<128xi1>
      %68 = arith.subi %58, %61 : tensor<128xi32>
      %69 = arith.index_cast %68 : tensor<128xi32> to tensor<128xindex>
      %70 = tt.addptr %2, %69 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %71 = tt.load %70 mask %67 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %72 = tt.load %14 mask %67 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %73 = arith.addf %71, %72 : tensor<128xf32>
      %74 = arith.subi %59, %61 : tensor<128xi32>
      %75 = arith.index_cast %74 : tensor<128xi32> to tensor<128xindex>
      %76 = tt.addptr %2, %75 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
      %77 = tt.load %76 mask %67 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %78 = tt.load %28 mask %67 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
      %79 = arith.addf %77, %78 : tensor<128xf32>
      %80 = arith.select %66, %79, %63 : tensor<128xi1>, tensor<128xf32>
      %81 = arith.select %66, %73, %65 : tensor<128xi1>, tensor<128xf32>
      tt.store %14, %81 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      tt.store %28, %80 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      %82 = arith.muli %61, %57 : tensor<128xi32>
      tt.store %36, %82 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
      tt.store %38, %80 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      tt.store %39, %81 mask %11 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
      scf.yield
    }
    %41 = tt.splat %c0 : index -> tensor<128xindex>
    %42 = arith.cmpi eq, %41, %9 : tensor<128xindex>
    %43 = arith.andi %11, %42 : tensor<128xi1>
    %44 = tt.addptr %arg0, %13 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %45 = tt.splat %cst : f32 -> tensor<128xf32>
    tt.store %44, %45 mask %43 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %46 = tt.load %14 mask %43 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    %47 = tt.addptr %arg0, %27 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    tt.store %47, %46 mask %43 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %48 = tt.splat %true : i1 -> tensor<128xi1>
    %49 = arith.xori %42, %48 : tensor<128xi1>
    %50 = arith.andi %11, %49 : tensor<128xi1>
    %51 = tt.splat %c-1 : index -> tensor<128xindex>
    %52 = arith.addi %13, %51 : tensor<128xindex>
    %53 = tt.addptr %2, %52 : !tt.ptr<f32>, tensor<128xindex> -> tensor<128x!tt.ptr<f32>>
    %54 = tt.load %53 mask %50 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    tt.store %44, %54 mask %50 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    %55 = tt.load %14 mask %50 : tensor<128xi1> : tensor<128x!tt.ptr<f32>> -> tensor<128xf32>
    tt.store %47, %55 mask %50 : tensor<128xi1> : tensor<128x!tt.ptr<f32>>, tensor<128xf32>
    return
  }
}
