// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_sliced_k_f16(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c32_i32 = arith.constant 32 : i32
    %c31_i32 = arith.constant 31 : i32
    %c32 = arith.constant 32 : index
    %c0 = arith.constant 0 : index
    %c-32 = arith.constant -32 : index
    %c-1 = arith.constant -1 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg4 : i32 to index
    %1 = arith.addi %arg4, %c31_i32 : i32
    %2 = arith.divsi %1, %c32_i32 : i32
    %3 = arith.addi %arg3, %c31_i32 : i32
    %4 = arith.divsi %3, %c32_i32 : i32
    %5 = arith.index_cast %2 : i32 to index
    %6 = arith.index_cast %4 : i32 to index
    %7 = arith.addi %arg5, %c31_i32 : i32
    %8 = arith.divsi %7, %c32_i32 : i32
    %9 = arith.index_cast %8 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%5), symbol(%6)) {
      %alloca = memref.alloca() : memref<32x32xf16>
      %alloca_0 = memref.alloca() : memref<32x32xf16>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %10 = arith.index_cast %arg7 : index to i32
      %11 = arith.muli %10, %c32_i32 : i32
      affine.parallel (%arg8, %arg9) = (0, 0) to (32, 32) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %12 = arith.index_cast %arg8 : index to i32
        %13 = arith.index_cast %arg9 : index to i32
        %14 = arith.muli %13, %c32_i32 : i32
        %15 = arith.addi %14, %12 : i32
        %16 = arith.index_cast %15 : i32 to index
        %17 = arith.subi %c-1, %16 : index
        %18 = arith.cmpi slt, %16, %c0 : index
        %19 = arith.select %18, %17, %16 : index
        %20 = arith.divsi %19, %c32 : index
        %21 = arith.subi %c-1, %20 : index
        %22 = arith.select %18, %21, %20 : index
        %23 = arith.remsi %16, %c32 : index
        %24 = arith.addi %23, %c32 : index
        %25 = arith.cmpi slt, %23, %c0 : index
        %26 = arith.select %25, %24, %23 : index
        %27 = arith.divsi %15, %c32_i32 : i32
        %28 = arith.index_cast %27 : i32 to index
        %29 = arith.addi %11, %27 : i32
        %30 = arith.muli %29, %arg5 : i32
        %31 = arith.index_cast %30 : i32 to index
        %32 = arith.muli %22, %c-32 : index
        %33 = affine.for %arg10 = 0 to %9 iter_args(%arg11 = %cst) -> (f32) {
          %34 = arith.muli %arg10, %c32 : index
          %35 = arith.addi %34, %31 : index
          %36 = arith.addi %35, %16 : index
          %37 = arith.addi %36, %32 : index
          %38 = memref.load %arg0[%37] : memref<?xf16>
          memref.store %38, %alloca[%28, %26] : memref<32x32xf16>
          %39 = affine.load %arg1[%arg6 * 32 + %arg8 - (%arg8 floordiv 32) * 32 + (%arg10 * 32 + %arg9 + %arg8 floordiv 32) * symbol(%0)] : memref<?xf16>
          memref.store %39, %alloca_0[%28, %26] : memref<32x32xf16>
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          %40 = affine.for %arg12 = 0 to 32 iter_args(%arg13 = %arg11) -> (f32) {
            %41 = affine.load %alloca[%arg9 + %arg8 floordiv 32, %arg12] : memref<32x32xf16>
            %42 = memref.load %alloca_0[%arg12, %26] : memref<32x32xf16>
            %43 = arith.extf %41 : f16 to f32
            %44 = arith.extf %42 : f16 to f32
            %45 = arith.mulf %43, %44 : f32
            %46 = arith.addf %arg13, %45 : f32
            affine.yield %46 : f32
          }
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          affine.yield %40 : f32
        }
        %34 = arith.truncf %33 : f32 to f16
        affine.store %34, %arg2[%arg6 * 32 + %arg8 - (%arg8 floordiv 32) * 32 + (%arg7 * 32 + %arg9 + %arg8 floordiv 32) * symbol(%0)] : memref<?xf16>
      }
    }
    return
  }
}
