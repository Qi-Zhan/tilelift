// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
#set = affine_set<(d0, d1, d2)[s0] : (d0 * 128 + d2 * 8 - s0 + d1 floordiv 2 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_8x8_sliced_k_f16x4_pack(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c128_i32 = arith.constant 128 : i32
    %c127_i32 = arith.constant 127 : i32
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c-128 = arith.constant -128 : index
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c-8 = arith.constant -8 : index
    %c32 = arith.constant 32 : index
    %c-1 = arith.constant -1 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %true = arith.constant true
    %cst = arith.constant 0.000000e+00 : f32
    %c32_i32 = arith.constant 32 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c16_i32 = arith.constant 16 : i32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.addi %arg4, %c127_i32 : i32
    %2 = arith.divsi %1, %c128_i32 : i32
    %3 = arith.addi %arg3, %c127_i32 : i32
    %4 = arith.divsi %3, %c128_i32 : i32
    %5 = arith.index_cast %2 : i32 to index
    %6 = arith.index_cast %4 : i32 to index
    %7 = arith.index_cast %arg4 : i32 to index
    %8 = arith.index_cast %arg5 : i32 to index
    %9 = arith.subi %c-8, %8 : index
    %10 = arith.addi %8, %c7 : index
    %11 = arith.cmpi slt, %10, %c0 : index
    %12 = arith.select %11, %9, %10 : index
    %13 = arith.divsi %12, %c8 : index
    %14 = arith.subi %c-1, %13 : index
    %15 = arith.select %11, %14, %13 : index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%5), symbol(%6)) {
      %alloca = memref.alloca() : memref<128x8xf16>
      %alloca_0 = memref.alloca() : memref<8x128xf16>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %16 = arith.index_cast %arg6 : index to i32
      %17 = arith.index_cast %arg7 : index to i32
      %18 = arith.muli %17, %c128_i32 : i32
      %19 = arith.muli %16, %c128_i32 : i32
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 16) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x8xf32>
        %20 = arith.index_cast %arg8 : index to i32
        %21 = arith.index_cast %arg9 : index to i32
        %22 = arith.muli %21, %c16_i32 : i32
        %23 = arith.addi %22, %20 : i32
        %24 = arith.index_cast %23 : i32 to index
        %25 = arith.subi %c-1, %24 : index
        %26 = arith.cmpi slt, %24, %c0 : index
        %27 = arith.select %26, %25, %24 : index
        %28 = arith.divsi %27, %c32 : index
        %29 = arith.subi %c-1, %28 : index
        %30 = arith.select %26, %29, %28 : index
        %31 = arith.divsi %23, %c2_i32 : i32
        %32 = arith.index_cast %31 : i32 to index
        %33 = arith.remsi %23, %c2_i32 : i32
        %34 = arith.cmpi eq, %33, %c0_i32 : i32
        %35 = arith.select %34, %c0_i32, %c4_i32 : i32
        %36 = arith.index_cast %35 : i32 to index
        %37 = arith.divsi %23, %c32_i32 : i32
        %38 = arith.index_cast %37 : i32 to index
        %39 = arith.remsi %23, %c32_i32 : i32
        %40 = arith.muli %39, %c4_i32 : i32
        %41 = arith.addi %18, %31 : i32
        %42 = arith.muli %41, %arg5 : i32
        %43 = arith.index_cast %42 : i32 to index
        %44 = arith.addi %19, %40 : i32
        %45 = affine.if #set(%arg7, %arg8, %arg9)[%0] -> i1 {
          affine.yield %true : i1
        } else {
          %47 = arith.cmpi sge, %44, %arg4 : i32
          affine.yield %47 : i1
        }
        %46 = arith.xori %45, %true : i1
        scf.if %46 {
          affine.for %arg10 = 0 to 8 {
            affine.for %arg11 = 0 to 8 {
              affine.store %cst, %alloca_1[%arg10, %arg11] : memref<8x8xf32>
            }
          }
          %47 = arith.addi %36, %c1 : index
          %48 = arith.addi %36, %c2 : index
          %49 = arith.addi %36, %c3 : index
          %50 = arith.muli %24, %c4 : index
          %51 = arith.muli %30, %c-128 : index
          %52 = arith.addi %50, %51 : index
          %53 = arith.addi %52, %c1 : index
          %54 = arith.addi %52, %c2 : index
          %55 = arith.addi %52, %c3 : index
          affine.for %arg10 = 0 to %15 {
            %56 = arith.muli %arg10, %c8 : index
            %57 = arith.addi %56, %43 : index
            %58 = arith.addi %57, %36 : index
            %59 = memref.load %arg0[%58] : memref<?xf16>
            memref.store %59, %alloca[%32, %36] : memref<128x8xf16>
            %60 = arith.addi %58, %c1 : index
            %61 = memref.load %arg0[%60] : memref<?xf16>
            memref.store %61, %alloca[%32, %47] : memref<128x8xf16>
            %62 = arith.addi %58, %c2 : index
            %63 = memref.load %arg0[%62] : memref<?xf16>
            memref.store %63, %alloca[%32, %48] : memref<128x8xf16>
            %64 = arith.addi %58, %c3 : index
            %65 = memref.load %arg0[%64] : memref<?xf16>
            memref.store %65, %alloca[%32, %49] : memref<128x8xf16>
            %66 = affine.load %arg1[%arg6 * 128 + %arg8 * 4 + %arg9 * 64 - ((%arg8 + %arg9 * 16) floordiv 32) * 128 + (%arg10 * 8 + (%arg8 + %arg9 * 16) floordiv 32) * symbol(%7)] : memref<?xf16>
            memref.store %66, %alloca_0[%38, %52] : memref<8x128xf16>
            %67 = affine.load %arg1[%arg6 * 128 + %arg8 * 4 + %arg9 * 64 - ((%arg8 + %arg9 * 16) floordiv 32) * 128 + (%arg10 * 8 + (%arg8 + %arg9 * 16) floordiv 32) * symbol(%7) + 1] : memref<?xf16>
            memref.store %67, %alloca_0[%38, %53] : memref<8x128xf16>
            %68 = affine.load %arg1[%arg6 * 128 + %arg8 * 4 + %arg9 * 64 - ((%arg8 + %arg9 * 16) floordiv 32) * 128 + (%arg10 * 8 + (%arg8 + %arg9 * 16) floordiv 32) * symbol(%7) + 2] : memref<?xf16>
            memref.store %68, %alloca_0[%38, %54] : memref<8x128xf16>
            %69 = affine.load %arg1[%arg6 * 128 + %arg8 * 4 + %arg9 * 64 - ((%arg8 + %arg9 * 16) floordiv 32) * 128 + (%arg10 * 8 + (%arg8 + %arg9 * 16) floordiv 32) * symbol(%7) + 3] : memref<?xf16>
            memref.store %69, %alloca_0[%38, %55] : memref<8x128xf16>
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
            affine.for %arg11 = 0 to 8 {
              affine.for %arg12 = 0 to 8 {
                affine.for %arg13 = 0 to 8 {
                  %70 = affine.load %alloca[%arg12 + %arg9 * 8, %arg11] : memref<128x8xf16>
                  %71 = affine.load %alloca_0[%arg11, %arg13 + %arg8 * 8] : memref<8x128xf16>
                  %72 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                  %74 = arith.extf %70 : f16 to f32
                  %75 = arith.extf %71 : f16 to f32
                  %73 = func.call @__nv_fmaf(%74, %75, %72) : (f32, f32, f32) -> f32
                  affine.store %73, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                }
              }
            }
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          }
          affine.for %arg10 = 0 to 8 {
            affine.for %arg11 = 0 to 8 step 4 {
              %56 = affine.load %alloca_1[%arg10, %arg11] : memref<8x8xf32>
              %76 = arith.truncf %56 : f32 to f16
              affine.store %76, %arg2[%arg11 + %arg8 * 8 + %arg6 * 128 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7)] : memref<?xf16>
              %57 = affine.load %alloca_1[%arg10, %arg11 + 1] : memref<8x8xf32>
              %77 = arith.truncf %57 : f32 to f16
              affine.store %77, %arg2[%arg11 + %arg8 * 8 + %arg6 * 128 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 1] : memref<?xf16>
              %58 = affine.load %alloca_1[%arg10, %arg11 + 2] : memref<8x8xf32>
              %78 = arith.truncf %58 : f32 to f16
              affine.store %78, %arg2[%arg11 + %arg8 * 8 + %arg6 * 128 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 2] : memref<?xf16>
              %59 = affine.load %alloca_1[%arg10, %arg11 + 3] : memref<8x8xf32>
              %79 = arith.truncf %59 : f32 to f16
              affine.store %79, %arg2[%arg11 + %arg8 * 8 + %arg6 * 128 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 3] : memref<?xf16>
            }
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
