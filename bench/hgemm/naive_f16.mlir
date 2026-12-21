// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
#set = affine_set<(d0, d1, d2, d3)[s0, s1] : (-d0 - d2 * 32 + s0 - 1 >= 0, -d1 - d3 * 32 + s1 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_naive_f16(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c32_i32 = arith.constant 32 : i32
    %c31_i32 = arith.constant 31 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.index_cast %arg5 : i32 to index
    %2 = arith.index_cast %arg4 : i32 to index
    %3 = arith.addi %arg4, %c31_i32 : i32
    %4 = arith.divsi %3, %c32_i32 : i32
    %5 = arith.addi %arg3, %c31_i32 : i32
    %6 = arith.divsi %5, %c32_i32 : i32
    %7 = arith.index_cast %4 : i32 to index
    %8 = arith.index_cast %6 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%7), symbol(%8)) {
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg8, %arg9) = (0, 0) to (32, 32) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%arg9, %arg8, %arg7, %arg6)[%0, %2] {
          %9 = affine.for %arg10 = 0 to %1 iter_args(%arg11 = %cst) -> (f32) {
            %10 = affine.load %arg0[%arg10 + (%arg9 + %arg7 * 32) * symbol(%1)] : memref<?xf16>
            %11 = affine.load %arg1[%arg10 * symbol(%2) + %arg8 + %arg6 * 32] : memref<?xf16>
            %12 = arith.extf %10 : f16 to f32
            %13 = arith.extf %11 : f16 to f32
            %14 = arith.mulf %12, %13 : f32
            %15 = arith.addf %arg11, %14 : f32
            affine.yield %15 : f32
          }
          %10 = arith.truncf %9 : f32 to f16
          affine.store %10, %arg2[%arg8 + %arg6 * 32 + (%arg9 + %arg7 * 32) * symbol(%2)] : memref<?xf16>
        }
      }
    }
    return
  }
}
