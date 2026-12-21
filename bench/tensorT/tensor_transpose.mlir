// SPDX-License-Identifier: LGPL-3.0-only
// Adapted from HeCBench tensorT by TileLift contributors (2026-05-18). See LICENSES/LGPL-3.0.txt.
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_tensorT_transpose(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xi32>, %arg5: memref<?xi32>, %arg6: memref<?xi32>, %arg7: memref<?xf64>, %arg8: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c3 = arith.constant 3 : index
    %c5863 = arith.constant 5863 : index
    %c0_i32 = arith.constant 0 : i32
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c34200 = arith.constant 34200 : index
    %c5863_i32 = arith.constant 5863 : i32
    %c0 = arith.constant 0 : index
    affine.parallel (%arg9) = (0) to (34200) {
      %alloca = memref.alloca() : memref<5900xf64>
      "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg10) = (0) to (256) {
        "polygeist.noop"(%arg10, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        scf.for %arg11 = %arg9 to %c34200 step %c34200 {
          %0 = arith.subi %arg11, %arg9 : index
          %1 = arith.divui %0, %c34200 : index
          %2 = arith.muli %1, %c34200 : index
          %3 = arith.addi %arg9, %2 : index
          %4 = arith.index_cast %3 : index to i32
          %5:2 = scf.for %arg12 = %c0 to %c3 step %c1 iter_args(%arg13 = %c0_i32, %arg14 = %4) -> (i32, i32) {
            %7 = arith.sitofp %arg14 : i32 to f32
            %8 = memref.load %arg2[%arg12] : memref<?xf32>
            %9 = arith.mulf %7, %8 : f32
            %10 = arith.fptosi %9 : f32 to i32
            %11 = memref.load %arg4[%arg12] : memref<?xi32>
            %12 = memref.load %arg0[%arg12] : memref<?xi32>
            %13 = arith.muli %10, %12 : i32
            %14 = arith.subi %arg14, %13 : i32
            %15 = arith.muli %11, %14 : i32
            %16 = arith.addi %arg13, %15 : i32
            scf.yield %16, %10 : i32, i32
          }
          %6 = arith.muli %4, %c5863_i32 : i32
          scf.for %arg12 = %arg10 to %c5863 step %c256 {
            %7 = arith.subi %arg12, %arg10 : index
            %8 = arith.divui %7, %c256 : index
            %9 = arith.muli %8, %c256 : index
            %10 = arith.addi %arg10, %9 : index
            %11 = arith.index_cast %10 : index to i32
            %12 = arith.addi %11, %6 : i32
            %13 = arith.index_cast %12 : i32 to index
            %14 = memref.load %arg7[%13] : memref<?xf64>
            memref.store %14, %alloca[%10] : memref<5900xf64>
          }
          "polygeist.barrier"(%arg10, %c0, %c0) : (index, index, index) -> ()
          scf.for %arg12 = %arg10 to %c5863 step %c256 {
            %7 = arith.subi %arg12, %arg10 : index
            %8 = arith.divui %7, %c256 : index
            %9 = arith.muli %8, %c256 : index
            %10 = arith.addi %arg10, %9 : index
            %11 = arith.index_cast %10 : index to i32
            %12:3 = scf.for %arg13 = %c0 to %c3 step %c1 iter_args(%arg14 = %c0_i32, %arg15 = %c0_i32, %arg16 = %11) -> (i32, i32, i32) {
              %17 = arith.sitofp %arg16 : i32 to f32
              %18 = memref.load %arg3[%arg13] : memref<?xf32>
              %19 = arith.mulf %17, %18 : f32
              %20 = arith.fptosi %19 : f32 to i32
              %21 = memref.load %arg1[%arg13] : memref<?xi32>
              %22 = arith.muli %20, %21 : i32
              %23 = arith.subi %arg16, %22 : i32
              %24 = memref.load %arg6[%arg13] : memref<?xi32>
              %25 = arith.muli %24, %23 : i32
              %26 = arith.addi %arg15, %25 : i32
              %27 = memref.load %arg5[%arg13] : memref<?xi32>
              %28 = arith.muli %27, %23 : i32
              %29 = arith.addi %arg14, %28 : i32
              scf.yield %29, %26, %20 : i32, i32, i32
            }
            %13 = arith.addi %5#0, %12#1 : i32
            %14 = arith.index_cast %13 : i32 to index
            %15 = arith.index_cast %12#0 : i32 to index
            %16 = memref.load %alloca[%15] : memref<5900xf64>
            memref.store %16, %arg8[%14] : memref<?xf64>
          }
          "polygeist.barrier"(%arg10, %c0, %c0) : (index, index, index) -> ()
        }
        affine.yield
      }
      affine.yield
    }
    return
  }
}
