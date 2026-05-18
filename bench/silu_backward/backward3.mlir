#map = affine_map<(d0, d1)[s0, s1] -> ((-d0 - d1 * 256 + s0 - s1 * 4 + 255) floordiv 256)>
#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_silu_backward3(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 1.000000e+00 : f32
    %c4_i32 = arith.constant 4 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c0 = arith.constant 0 : index
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %c4_i64 = arith.constant 4 : i64
    %0 = arith.divsi %arg3, %c4_i64 : i64
    %1 = arith.index_cast %0 : i64 to index
    %2 = arith.addi %0, %c255_i64 : i64
    %3 = arith.divsi %2, %c256_i64 : i64
    %4 = arith.trunci %3 : i64 to i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg3 : i64 to index
    %7 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %8 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %9 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg4) = (0) to (symbol(%5)) {
      "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %10 = arith.index_cast %arg4 : index to i32
      %11 = arith.extui %10 : i32 to i64
      %12 = arith.muli %11, %c256_i64 : i64
      affine.parallel (%arg5) = (0) to (256) {
        "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %13 = arith.index_cast %arg5 : index to i32
        %14 = arith.extui %13 : i32 to i64
        %15 = arith.addi %12, %14 : i64
        affine.if #set(%arg5, %arg4)[%1] {
          %16 = arith.index_cast %15 : i64 to index
          %17 = arith.index_cast %16 : index to i32
          %18 = arith.muli %17, %c4_i32 : i32
          %19 = llvm.getelementptr %7[%18] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %20 = llvm.load %19 : !llvm.ptr -> f32
          %21 = arith.addi %18, %c1_i32 : i32
          %22 = llvm.getelementptr %7[%21] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %23 = llvm.load %22 : !llvm.ptr -> f32
          %24 = arith.addi %18, %c2_i32 : i32
          %25 = llvm.getelementptr %7[%24] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %26 = llvm.load %25 : !llvm.ptr -> f32
          %27 = arith.addi %18, %c3_i32 : i32
          %28 = llvm.getelementptr %7[%27] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %29 = llvm.load %28 : !llvm.ptr -> f32
          %30 = llvm.getelementptr %8[%18] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %31 = llvm.load %30 : !llvm.ptr -> f32
          %32 = llvm.getelementptr %8[%21] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %33 = llvm.load %32 : !llvm.ptr -> f32
          %34 = llvm.getelementptr %8[%24] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %35 = llvm.load %34 : !llvm.ptr -> f32
          %36 = llvm.getelementptr %8[%27] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %37 = llvm.load %36 : !llvm.ptr -> f32
          %38 = arith.negf %20 : f32
          %39 = math.exp %38 : f32
          %40 = arith.addf %39, %cst : f32
          %41 = arith.divf %cst, %40 : f32
          %42 = arith.negf %23 : f32
          %43 = math.exp %42 : f32
          %44 = arith.addf %43, %cst : f32
          %45 = arith.divf %cst, %44 : f32
          %46 = arith.negf %26 : f32
          %47 = math.exp %46 : f32
          %48 = arith.addf %47, %cst : f32
          %49 = arith.divf %cst, %48 : f32
          %50 = arith.negf %29 : f32
          %51 = math.exp %50 : f32
          %52 = arith.addf %51, %cst : f32
          %53 = arith.divf %cst, %52 : f32
          %54 = arith.subf %cst, %41 : f32
          %55 = arith.mulf %20, %54 : f32
          %56 = arith.addf %55, %cst : f32
          %57 = arith.mulf %41, %56 : f32
          %58 = arith.subf %cst, %45 : f32
          %59 = arith.mulf %23, %58 : f32
          %60 = arith.addf %59, %cst : f32
          %61 = arith.mulf %45, %60 : f32
          %62 = arith.subf %cst, %49 : f32
          %63 = arith.mulf %26, %62 : f32
          %64 = arith.addf %63, %cst : f32
          %65 = arith.mulf %49, %64 : f32
          %66 = arith.subf %cst, %53 : f32
          %67 = arith.mulf %29, %66 : f32
          %68 = arith.addf %67, %cst : f32
          %69 = arith.mulf %53, %68 : f32
          %70 = arith.mulf %31, %57 : f32
          %71 = arith.mulf %33, %61 : f32
          %72 = arith.mulf %35, %65 : f32
          %73 = arith.mulf %37, %69 : f32
          %74 = llvm.getelementptr %9[%18] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %70, %74 : f32, !llvm.ptr
          %75 = llvm.getelementptr %9[%21] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %71, %75 : f32, !llvm.ptr
          %76 = llvm.getelementptr %9[%24] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %72, %76 : f32, !llvm.ptr
          %77 = llvm.getelementptr %9[%27] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %73, %77 : f32, !llvm.ptr
        }
        affine.for %arg6 = 0 to #map(%arg5, %arg4)[%6, %1] {
          %16 = affine.load %arg1[%arg6 * 256 + %arg5 + %arg4 * 256 + symbol(%1) * 4] : memref<?xf32>
          %17 = arith.negf %16 : f32
          %18 = math.exp %17 : f32
          %19 = arith.addf %18, %cst : f32
          %20 = arith.divf %cst, %19 : f32
          %21 = arith.subf %cst, %20 : f32
          %22 = arith.mulf %16, %21 : f32
          %23 = arith.addf %22, %cst : f32
          %24 = arith.mulf %20, %23 : f32
          %25 = affine.load %arg0[%arg6 * 256 + %arg5 + %arg4 * 256 + symbol(%1) * 4] : memref<?xf32>
          %26 = arith.mulf %25, %24 : f32
          affine.store %26, %arg2[%arg6 * 256 + %arg5 + %arg4 * 256 + symbol(%1) * 4] : memref<?xf32>
        }
      }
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
