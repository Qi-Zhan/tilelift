#map = affine_map<(d0, d1)[s0, s1] -> ((-d0 - d1 * 256 + s0 - s1 * 4 + 255) floordiv 256)>
#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_silu_forward2(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 1.000000e+00 : f32
    %c4_i32 = arith.constant 4 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c0 = arith.constant 0 : index
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %c4_i64 = arith.constant 4 : i64
    %0 = arith.divsi %arg2, %c4_i64 : i64
    %1 = arith.index_cast %0 : i64 to index
    %2 = arith.addi %0, %c255_i64 : i64
    %3 = arith.divsi %2, %c256_i64 : i64
    %4 = arith.trunci %3 : i64 to i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg2 : i64 to index
    %7 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %8 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg3) = (0) to (symbol(%5)) {
      "polygeist.noop"(%arg3, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %9 = arith.index_cast %arg3 : index to i32
      %10 = arith.extui %9 : i32 to i64
      %11 = arith.muli %10, %c256_i64 : i64
      affine.parallel (%arg4) = (0) to (256) {
        "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %12 = arith.index_cast %arg4 : index to i32
        %13 = arith.extui %12 : i32 to i64
        %14 = arith.addi %11, %13 : i64
        affine.if #set(%arg4, %arg3)[%1] {
          %15 = arith.index_cast %14 : i64 to index
          %16 = arith.index_cast %15 : index to i32
          %17 = arith.muli %16, %c4_i32 : i32
          %18 = llvm.getelementptr %7[%17] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %19 = llvm.load %18 : !llvm.ptr -> f32
          %20 = arith.addi %17, %c1_i32 : i32
          %21 = llvm.getelementptr %7[%20] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %22 = llvm.load %21 : !llvm.ptr -> f32
          %23 = arith.addi %17, %c2_i32 : i32
          %24 = llvm.getelementptr %7[%23] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %25 = llvm.load %24 : !llvm.ptr -> f32
          %26 = arith.addi %17, %c3_i32 : i32
          %27 = llvm.getelementptr %7[%26] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %28 = llvm.load %27 : !llvm.ptr -> f32
          %29 = arith.negf %19 : f32
          %30 = math.exp %29 : f32
          %31 = arith.addf %30, %cst : f32
          %32 = arith.divf %19, %31 : f32
          %33 = arith.negf %22 : f32
          %34 = math.exp %33 : f32
          %35 = arith.addf %34, %cst : f32
          %36 = arith.divf %22, %35 : f32
          %37 = arith.negf %25 : f32
          %38 = math.exp %37 : f32
          %39 = arith.addf %38, %cst : f32
          %40 = arith.divf %25, %39 : f32
          %41 = arith.negf %28 : f32
          %42 = math.exp %41 : f32
          %43 = arith.addf %42, %cst : f32
          %44 = arith.divf %28, %43 : f32
          %45 = llvm.getelementptr %8[%17] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %32, %45 : f32, !llvm.ptr
          %46 = llvm.getelementptr %8[%20] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %36, %46 : f32, !llvm.ptr
          %47 = llvm.getelementptr %8[%23] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %40, %47 : f32, !llvm.ptr
          %48 = llvm.getelementptr %8[%26] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %44, %48 : f32, !llvm.ptr
        }
        affine.for %arg5 = 0 to #map(%arg4, %arg3)[%6, %1] {
          %15 = affine.load %arg0[%arg5 * 256 + %arg4 + %arg3 * 256 + symbol(%1) * 4] : memref<?xf32>
          %16 = arith.negf %15 : f32
          %17 = math.exp %16 : f32
          %18 = arith.addf %17, %cst : f32
          %19 = arith.divf %15, %18 : f32
          affine.store %19, %arg1[%arg5 * 256 + %arg4 + %arg3 * 256 + symbol(%1) * 4] : memref<?xf32>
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
