// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
#set = affine_set<(d0, d1, d2)[s0] : (d0 * 128 + d2 * 8 - s0 + d1 floordiv 2 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c128_i32 = arith.constant 128 : i32
    %c127_i32 = arith.constant 127 : i32
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c-8 = arith.constant -8 : index
    %c-1 = arith.constant -1 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %true = arith.constant true
    %c31_i32 = arith.constant 31 : i32
    %c32_i32 = arith.constant 32 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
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
      %alloca = memref.alloca() : memref<8x132xf16>
      %alloca_0 = memref.alloca() : memref<8x132xf16>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %16 = arith.index_cast %arg6 : index to i32
      %17 = arith.index_cast %arg7 : index to i32
      %18 = arith.muli %17, %c128_i32 : i32
      %19 = arith.muli %16, %c128_i32 : i32
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 16) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x8xf32>
        %alloca_2 = memref.alloca() : memref<8xf16>
        %alloca_3 = memref.alloca() : memref<8xf16>
        %20 = arith.index_cast %arg8 : index to i32
        %21 = arith.index_cast %arg9 : index to i32
        %22 = arith.muli %21, %c16_i32 : i32
        %23 = arith.addi %22, %20 : i32
        affine.for %arg10 = 0 to 8 {
          affine.for %arg11 = 0 to 8 {
            affine.store %cst, %alloca_1[%arg10, %arg11] : memref<8x8xf32>
          }
        }
        %24 = arith.divsi %23, %c2_i32 : i32
        %25 = arith.index_cast %24 : i32 to index
        %26 = arith.andi %23, %c1_i32 : i32
        %27 = arith.shli %26, %c2_i32 : i32
        %28 = arith.index_cast %27 : i32 to index
        %29 = arith.divsi %23, %c32_i32 : i32
        %30 = arith.index_cast %29 : i32 to index
        %31 = arith.andi %23, %c31_i32 : i32
        %32 = arith.shli %31, %c2_i32 : i32
        %33 = arith.index_cast %32 : i32 to index
        %34 = arith.addi %18, %24 : i32
        %35 = arith.muli %34, %arg5 : i32
        %36 = arith.index_cast %35 : i32 to index
        %37 = arith.addi %19, %32 : i32
        %38 = arith.index_cast %37 : i32 to index
        %39 = affine.if #set(%arg7, %arg8, %arg9)[%0] -> i1 {
          affine.yield %true : i1
        } else {
          %41 = arith.cmpi sge, %37, %arg4 : i32
          affine.yield %41 : i1
        }
        %40 = arith.xori %39, %true : i1
        scf.if %40 {
          %41 = arith.addi %28, %c1 : index
          %42 = arith.addi %28, %c2 : index
          %43 = arith.addi %28, %c3 : index
          %44 = arith.addi %33, %c1 : index
          %45 = arith.addi %33, %c2 : index
          %46 = arith.addi %33, %c3 : index
          affine.for %arg10 = 0 to %15 {
            %47 = arith.muli %arg10, %c8 : index
            %48 = arith.addi %47, %36 : index
            %49 = arith.addi %48, %28 : index
            %50 = memref.load %arg0[%49] : memref<?xf16>
            %51 = arith.addi %49, %c1 : index
            %52 = memref.load %arg0[%51] : memref<?xf16>
            %53 = arith.addi %49, %c2 : index
            %54 = memref.load %arg0[%53] : memref<?xf16>
            %55 = arith.addi %49, %c3 : index
            %56 = memref.load %arg0[%55] : memref<?xf16>
            %57 = arith.addi %47, %30 : index
            %58 = arith.muli %57, %7 : index
            %59 = arith.addi %58, %38 : index
            %60 = memref.load %arg1[%59] : memref<?xf16>
            %61 = arith.addi %59, %c1 : index
            %62 = memref.load %arg1[%61] : memref<?xf16>
            %63 = arith.addi %59, %c2 : index
            %64 = memref.load %arg1[%63] : memref<?xf16>
            %65 = arith.addi %59, %c3 : index
            %66 = memref.load %arg1[%65] : memref<?xf16>
            memref.store %50, %alloca[%28, %25] : memref<8x132xf16>
            memref.store %52, %alloca[%41, %25] : memref<8x132xf16>
            memref.store %54, %alloca[%42, %25] : memref<8x132xf16>
            memref.store %56, %alloca[%43, %25] : memref<8x132xf16>
            memref.store %60, %alloca_0[%30, %33] : memref<8x132xf16>
            memref.store %62, %alloca_0[%30, %44] : memref<8x132xf16>
            memref.store %64, %alloca_0[%30, %45] : memref<8x132xf16>
            memref.store %66, %alloca_0[%30, %46] : memref<8x132xf16>
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
            affine.for %arg11 = 0 to 8 {
              %67 = affine.load %alloca[%arg11, %arg9 * 4] : memref<8x132xf16>
              affine.store %67, %alloca_3[0] : memref<8xf16>
              %68 = affine.load %alloca[%arg11, %arg9 * 4 + 1] : memref<8x132xf16>
              affine.store %68, %alloca_3[1] : memref<8xf16>
              %69 = affine.load %alloca[%arg11, %arg9 * 4 + 2] : memref<8x132xf16>
              affine.store %69, %alloca_3[2] : memref<8xf16>
              %70 = affine.load %alloca[%arg11, %arg9 * 4 + 3] : memref<8x132xf16>
              affine.store %70, %alloca_3[3] : memref<8xf16>
              %71 = affine.load %alloca[%arg11, %arg9 * 4 + 64] : memref<8x132xf16>
              affine.store %71, %alloca_3[4] : memref<8xf16>
              %72 = affine.load %alloca[%arg11, %arg9 * 4 + 65] : memref<8x132xf16>
              affine.store %72, %alloca_3[5] : memref<8xf16>
              %73 = affine.load %alloca[%arg11, %arg9 * 4 + 66] : memref<8x132xf16>
              affine.store %73, %alloca_3[6] : memref<8xf16>
              %74 = affine.load %alloca[%arg11, %arg9 * 4 + 67] : memref<8x132xf16>
              affine.store %74, %alloca_3[7] : memref<8xf16>
              %75 = affine.load %alloca_0[%arg11, %arg8 * 4] : memref<8x132xf16>
              affine.store %75, %alloca_2[0] : memref<8xf16>
              %76 = affine.load %alloca_0[%arg11, %arg8 * 4 + 1] : memref<8x132xf16>
              affine.store %76, %alloca_2[1] : memref<8xf16>
              %77 = affine.load %alloca_0[%arg11, %arg8 * 4 + 2] : memref<8x132xf16>
              affine.store %77, %alloca_2[2] : memref<8xf16>
              %78 = affine.load %alloca_0[%arg11, %arg8 * 4 + 3] : memref<8x132xf16>
              affine.store %78, %alloca_2[3] : memref<8xf16>
              %79 = affine.load %alloca_0[%arg11, %arg8 * 4 + 64] : memref<8x132xf16>
              affine.store %79, %alloca_2[4] : memref<8xf16>
              %80 = affine.load %alloca_0[%arg11, %arg8 * 4 + 65] : memref<8x132xf16>
              affine.store %80, %alloca_2[5] : memref<8xf16>
              %81 = affine.load %alloca_0[%arg11, %arg8 * 4 + 66] : memref<8x132xf16>
              affine.store %81, %alloca_2[6] : memref<8xf16>
              %82 = affine.load %alloca_0[%arg11, %arg8 * 4 + 67] : memref<8x132xf16>
              affine.store %82, %alloca_2[7] : memref<8xf16>
              affine.for %arg12 = 0 to 8 {
                affine.for %arg13 = 0 to 8 {
                  %83 = affine.load %alloca_3[%arg12] : memref<8xf16>
                  %84 = affine.load %alloca_2[%arg13] : memref<8xf16>
                  %85 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                  %87 = arith.extf %83 : f16 to f32
                  %88 = arith.extf %84 : f16 to f32
                  %86 = func.call @__nv_fmaf(%87, %88, %85) : (f32, f32, f32) -> f32
                  affine.store %86, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                }
              }
            }
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          }
          affine.for %arg10 = 0 to 4 {
            %47 = affine.load %alloca_1[%arg10, 0] : memref<8x8xf32>
            %89 = arith.truncf %47 : f32 to f16
            affine.store %89, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4) * symbol(%7)] : memref<?xf16>
            %48 = affine.load %alloca_1[%arg10, 1] : memref<8x8xf32>
            %90 = arith.truncf %48 : f32 to f16
            affine.store %90, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4) * symbol(%7) + 1] : memref<?xf16>
            %49 = affine.load %alloca_1[%arg10, 2] : memref<8x8xf32>
            %91 = arith.truncf %49 : f32 to f16
            affine.store %91, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4) * symbol(%7) + 2] : memref<?xf16>
            %50 = affine.load %alloca_1[%arg10, 3] : memref<8x8xf32>
            %92 = arith.truncf %50 : f32 to f16
            affine.store %92, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4) * symbol(%7) + 3] : memref<?xf16>
            %51 = affine.load %alloca_1[%arg10, 4] : memref<8x8xf32>
            %93 = arith.truncf %51 : f32 to f16
            affine.store %93, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4) * symbol(%7) + 64] : memref<?xf16>
            %52 = affine.load %alloca_1[%arg10, 5] : memref<8x8xf32>
            %94 = arith.truncf %52 : f32 to f16
            affine.store %94, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4) * symbol(%7) + 65] : memref<?xf16>
            %53 = affine.load %alloca_1[%arg10, 6] : memref<8x8xf32>
            %95 = arith.truncf %53 : f32 to f16
            affine.store %95, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4) * symbol(%7) + 66] : memref<?xf16>
            %54 = affine.load %alloca_1[%arg10, 7] : memref<8x8xf32>
            %96 = arith.truncf %54 : f32 to f16
            affine.store %96, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4) * symbol(%7) + 67] : memref<?xf16>
          }
          affine.for %arg10 = 0 to 4 {
            %47 = affine.load %alloca_1[%arg10 + 4, 0] : memref<8x8xf32>
            %97 = arith.truncf %47 : f32 to f16
            affine.store %97, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4 + 64) * symbol(%7)] : memref<?xf16>
            %48 = affine.load %alloca_1[%arg10 + 4, 1] : memref<8x8xf32>
            %98 = arith.truncf %48 : f32 to f16
            affine.store %98, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4 + 64) * symbol(%7) + 1] : memref<?xf16>
            %49 = affine.load %alloca_1[%arg10 + 4, 2] : memref<8x8xf32>
            %99 = arith.truncf %49 : f32 to f16
            affine.store %99, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4 + 64) * symbol(%7) + 2] : memref<?xf16>
            %50 = affine.load %alloca_1[%arg10 + 4, 3] : memref<8x8xf32>
            %100 = arith.truncf %50 : f32 to f16
            affine.store %100, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4 + 64) * symbol(%7) + 3] : memref<?xf16>
            %51 = affine.load %alloca_1[%arg10 + 4, 4] : memref<8x8xf32>
            %101 = arith.truncf %51 : f32 to f16
            affine.store %101, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4 + 64) * symbol(%7) + 64] : memref<?xf16>
            %52 = affine.load %alloca_1[%arg10 + 4, 5] : memref<8x8xf32>
            %102 = arith.truncf %52 : f32 to f16
            affine.store %102, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4 + 64) * symbol(%7) + 65] : memref<?xf16>
            %53 = affine.load %alloca_1[%arg10 + 4, 6] : memref<8x8xf32>
            %103 = arith.truncf %53 : f32 to f16
            affine.store %103, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4 + 64) * symbol(%7) + 66] : memref<?xf16>
            %54 = affine.load %alloca_1[%arg10 + 4, 7] : memref<8x8xf32>
            %104 = arith.truncf %54 : f32 to f16
            affine.store %104, %arg2[%arg6 * 128 + %arg8 * 4 + (%arg10 + %arg7 * 128 + %arg9 * 4 + 64) * symbol(%7) + 67] : memref<?xf16>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
