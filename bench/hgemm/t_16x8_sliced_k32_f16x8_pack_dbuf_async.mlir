// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-21). See LICENSES/GPL-3.0.txt.
#set = affine_set<(d0, d1, d2)[s0] : (d0 * 128 + d1 + d2 * 16 - s0 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf_async(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c128_i32 = arith.constant 128 : i32
    %c127_i32 = arith.constant 127 : i32
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c7 = arith.constant 7 : index
    %c6 = arith.constant 6 : index
    %c5 = arith.constant 5 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c-128 = arith.constant -128 : index
    %c-32 = arith.constant -32 : index
    %c31 = arith.constant 31 : index
    %c-1 = arith.constant -1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c-1_i32 = arith.constant -1 : i32
    %true = arith.constant true
    %c9_i32 = arith.constant 9 : i32
    %c10_i32 = arith.constant 10 : i32
    %c11_i32 = arith.constant 11 : i32
    %c12_i32 = arith.constant 12 : i32
    %c13_i32 = arith.constant 13 : i32
    %c14_i32 = arith.constant 14 : i32
    %c15_i32 = arith.constant 15 : i32
    %c7_i32 = arith.constant 7 : i32
    %c6_i32 = arith.constant 6 : i32
    %c5_i32 = arith.constant 5 : i32
    %c3_i32 = arith.constant 3 : i32
    %c2_i32 = arith.constant 2 : i32
    %c32_i32 = arith.constant 32 : i32
    %c4_i32 = arith.constant 4 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
    %c16_i32 = arith.constant 16 : i32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.index_cast %arg4 : i32 to index
    %2 = arith.index_cast %arg5 : i32 to index
    %3 = arith.addi %arg4, %c127_i32 : i32
    %4 = arith.divsi %3, %c128_i32 : i32
    %5 = arith.addi %arg3, %c127_i32 : i32
    %6 = arith.divsi %5, %c128_i32 : i32
    %7 = arith.index_cast %4 : i32 to index
    %8 = arith.index_cast %6 : i32 to index
    %9 = arith.subi %c-32, %2 : index
    %10 = arith.addi %2, %c31 : index
    %11 = arith.cmpi slt, %10, %c0 : index
    %12 = arith.select %11, %9, %10 : index
    %13 = arith.divsi %12, %c32 : index
    %14 = arith.subi %c-1, %13 : index
    %15 = arith.select %11, %14, %13 : index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%7), symbol(%8)) {
      %alloca = memref.alloca() : memref<2x32x136xf16>
      %alloca_0 = memref.alloca() : memref<2x32x136xf16>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %16 = arith.index_cast %arg6 : index to i32
      %17 = arith.muli %16, %c128_i32 : i32
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 8) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<16x8xf32>
        %alloca_2 = memref.alloca() : memref<8xf16>
        %alloca_3 = memref.alloca() : memref<16xf16>
        %alloca_4 = memref.alloca() : memref<32xf16>
        %18 = arith.index_cast %arg8 : index to i32
        %19 = arith.index_cast %arg9 : index to i32
        %20 = arith.muli %19, %c16_i32 : i32
        %21 = arith.addi %20, %18 : i32
        %22 = arith.index_cast %21 : i32 to index
        %23 = arith.subi %c-1, %22 : index
        %24 = arith.cmpi slt, %22, %c0 : index
        %25 = arith.select %24, %23, %22 : index
        %26 = arith.divsi %25, %c4 : index
        %27 = arith.subi %c-1, %26 : index
        %28 = arith.select %24, %27, %26 : index
        affine.for %arg10 = 0 to 16 {
          affine.for %arg11 = 0 to 8 {
            affine.store %cst, %alloca_1[%arg10, %arg11] : memref<16x8xf32>
          }
        }
        %29 = arith.divsi %21, %c4_i32 : i32
        %30 = arith.index_cast %29 : i32 to index
        %31 = arith.remsi %21, %c4_i32 : i32
        %32 = arith.muli %31, %c32_i32 : i32
        %33 = arith.addi %17, %32 : i32
        %34 = affine.if #set(%arg7, %arg8, %arg9)[%0] -> i1 {
          affine.yield %true : i1
        } else {
          %36 = arith.cmpi sge, %33, %arg4 : i32
          affine.yield %36 : i1
        }
        %35 = arith.xori %34, %true : i1
        scf.if %35 {
          %36 = arith.muli %22, %c32 : index
          %37 = arith.muli %28, %c-128 : index
          affine.for %arg10 = 0 to 32 step 8 {
            %85 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg9 * 4 + %arg8 floordiv 4) * symbol(%1)] : memref<?xf16>
            %86 = arith.addi %arg10, %36 : index
            %87 = arith.addi %86, %37 : index
            memref.store %85, %alloca_0[%c0, %30, %87] : memref<2x32x136xf16>
            %88 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 1] : memref<?xf16>
            %89 = arith.addi %87, %c1 : index
            memref.store %88, %alloca_0[%c0, %30, %89] : memref<2x32x136xf16>
            %90 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 2] : memref<?xf16>
            %91 = arith.addi %87, %c2 : index
            memref.store %90, %alloca_0[%c0, %30, %91] : memref<2x32x136xf16>
            %92 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 3] : memref<?xf16>
            %93 = arith.addi %87, %c3 : index
            memref.store %92, %alloca_0[%c0, %30, %93] : memref<2x32x136xf16>
            %94 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 4] : memref<?xf16>
            %95 = arith.addi %87, %c4 : index
            memref.store %94, %alloca_0[%c0, %30, %95] : memref<2x32x136xf16>
            %96 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 5] : memref<?xf16>
            %97 = arith.addi %87, %c5 : index
            memref.store %96, %alloca_0[%c0, %30, %97] : memref<2x32x136xf16>
            %98 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 6] : memref<?xf16>
            %99 = arith.addi %87, %c6 : index
            memref.store %98, %alloca_0[%c0, %30, %99] : memref<2x32x136xf16>
            %100 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 7] : memref<?xf16>
            %101 = arith.addi %87, %c7 : index
            memref.store %100, %alloca_0[%c0, %30, %101] : memref<2x32x136xf16>
            %102 = affine.load %arg0[%arg10 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2)] : memref<?xf16>
            affine.store %102, %alloca_4[%arg10] : memref<32xf16>
            %103 = affine.load %arg0[%arg10 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 1] : memref<?xf16>
            affine.store %103, %alloca_4[%arg10 + 1] : memref<32xf16>
            %104 = affine.load %arg0[%arg10 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 2] : memref<?xf16>
            affine.store %104, %alloca_4[%arg10 + 2] : memref<32xf16>
            %105 = affine.load %arg0[%arg10 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 3] : memref<?xf16>
            affine.store %105, %alloca_4[%arg10 + 3] : memref<32xf16>
            %106 = affine.load %arg0[%arg10 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 4] : memref<?xf16>
            affine.store %106, %alloca_4[%arg10 + 4] : memref<32xf16>
            %107 = affine.load %arg0[%arg10 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 5] : memref<?xf16>
            affine.store %107, %alloca_4[%arg10 + 5] : memref<32xf16>
            %108 = affine.load %arg0[%arg10 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 6] : memref<?xf16>
            affine.store %108, %alloca_4[%arg10 + 6] : memref<32xf16>
            %109 = affine.load %arg0[%arg10 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 7] : memref<?xf16>
            affine.store %109, %alloca_4[%arg10 + 7] : memref<32xf16>
          }
          affine.for %arg10 = 0 to 32 {
            %85 = affine.load %alloca_4[%arg10] : memref<32xf16>
            affine.store %85, %alloca[0, %arg10, %arg8 + %arg9 * 16] : memref<2x32x136xf16>
          }
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          %38 = arith.index_cast %20 : i32 to index
          %39 = arith.addi %20, %c1_i32 : i32
          %40 = arith.index_cast %39 : i32 to index
          %41 = arith.addi %20, %c2_i32 : i32
          %42 = arith.index_cast %41 : i32 to index
          %43 = arith.addi %20, %c3_i32 : i32
          %44 = arith.index_cast %43 : i32 to index
          %45 = arith.addi %20, %c4_i32 : i32
          %46 = arith.index_cast %45 : i32 to index
          %47 = arith.addi %20, %c5_i32 : i32
          %48 = arith.index_cast %47 : i32 to index
          %49 = arith.addi %20, %c6_i32 : i32
          %50 = arith.index_cast %49 : i32 to index
          %51 = arith.addi %20, %c7_i32 : i32
          %52 = arith.index_cast %51 : i32 to index
          %53 = arith.addi %20, %c8_i32 : i32
          %54 = arith.index_cast %53 : i32 to index
          %55 = arith.addi %20, %c9_i32 : i32
          %56 = arith.index_cast %55 : i32 to index
          %57 = arith.addi %20, %c10_i32 : i32
          %58 = arith.index_cast %57 : i32 to index
          %59 = arith.addi %20, %c11_i32 : i32
          %60 = arith.index_cast %59 : i32 to index
          %61 = arith.addi %20, %c12_i32 : i32
          %62 = arith.index_cast %61 : i32 to index
          %63 = arith.addi %20, %c13_i32 : i32
          %64 = arith.index_cast %63 : i32 to index
          %65 = arith.addi %20, %c14_i32 : i32
          %66 = arith.index_cast %65 : i32 to index
          %67 = arith.addi %20, %c15_i32 : i32
          %68 = arith.index_cast %67 : i32 to index
          %69 = arith.muli %18, %c8_i32 : i32
          %70 = arith.index_cast %69 : i32 to index
          %71 = arith.addi %69, %c1_i32 : i32
          %72 = arith.index_cast %71 : i32 to index
          %73 = arith.addi %69, %c2_i32 : i32
          %74 = arith.index_cast %73 : i32 to index
          %75 = arith.addi %69, %c3_i32 : i32
          %76 = arith.index_cast %75 : i32 to index
          %77 = arith.addi %69, %c4_i32 : i32
          %78 = arith.index_cast %77 : i32 to index
          %79 = arith.addi %69, %c5_i32 : i32
          %80 = arith.index_cast %79 : i32 to index
          %81 = arith.addi %69, %c6_i32 : i32
          %82 = arith.index_cast %81 : i32 to index
          %83 = arith.addi %69, %c7_i32 : i32
          %84 = arith.index_cast %83 : i32 to index
          affine.for %arg10 = 1 to %15 {
            %85 = arith.index_cast %arg10 : index to i32
            %86 = arith.addi %85, %c-1_i32 : i32
            %87 = arith.andi %86, %c1_i32 : i32
            %88 = arith.andi %85, %c1_i32 : i32
            %89 = arith.index_cast %87 : i32 to index
            affine.for %arg11 = 0 to 32 {
              %91 = memref.load %alloca[%89, %arg11, %38] : memref<2x32x136xf16>
              affine.store %91, %alloca_3[0] : memref<16xf16>
              %92 = memref.load %alloca[%89, %arg11, %40] : memref<2x32x136xf16>
              affine.store %92, %alloca_3[1] : memref<16xf16>
              %93 = memref.load %alloca[%89, %arg11, %42] : memref<2x32x136xf16>
              affine.store %93, %alloca_3[2] : memref<16xf16>
              %94 = memref.load %alloca[%89, %arg11, %44] : memref<2x32x136xf16>
              affine.store %94, %alloca_3[3] : memref<16xf16>
              %95 = memref.load %alloca[%89, %arg11, %46] : memref<2x32x136xf16>
              affine.store %95, %alloca_3[4] : memref<16xf16>
              %96 = memref.load %alloca[%89, %arg11, %48] : memref<2x32x136xf16>
              affine.store %96, %alloca_3[5] : memref<16xf16>
              %97 = memref.load %alloca[%89, %arg11, %50] : memref<2x32x136xf16>
              affine.store %97, %alloca_3[6] : memref<16xf16>
              %98 = memref.load %alloca[%89, %arg11, %52] : memref<2x32x136xf16>
              affine.store %98, %alloca_3[7] : memref<16xf16>
              %99 = memref.load %alloca[%89, %arg11, %54] : memref<2x32x136xf16>
              affine.store %99, %alloca_3[8] : memref<16xf16>
              %100 = memref.load %alloca[%89, %arg11, %56] : memref<2x32x136xf16>
              affine.store %100, %alloca_3[9] : memref<16xf16>
              %101 = memref.load %alloca[%89, %arg11, %58] : memref<2x32x136xf16>
              affine.store %101, %alloca_3[10] : memref<16xf16>
              %102 = memref.load %alloca[%89, %arg11, %60] : memref<2x32x136xf16>
              affine.store %102, %alloca_3[11] : memref<16xf16>
              %103 = memref.load %alloca[%89, %arg11, %62] : memref<2x32x136xf16>
              affine.store %103, %alloca_3[12] : memref<16xf16>
              %104 = memref.load %alloca[%89, %arg11, %64] : memref<2x32x136xf16>
              affine.store %104, %alloca_3[13] : memref<16xf16>
              %105 = memref.load %alloca[%89, %arg11, %66] : memref<2x32x136xf16>
              affine.store %105, %alloca_3[14] : memref<16xf16>
              %106 = memref.load %alloca[%89, %arg11, %68] : memref<2x32x136xf16>
              affine.store %106, %alloca_3[15] : memref<16xf16>
              %107 = memref.load %alloca_0[%89, %arg11, %70] : memref<2x32x136xf16>
              affine.store %107, %alloca_2[0] : memref<8xf16>
              %108 = memref.load %alloca_0[%89, %arg11, %72] : memref<2x32x136xf16>
              affine.store %108, %alloca_2[1] : memref<8xf16>
              %109 = memref.load %alloca_0[%89, %arg11, %74] : memref<2x32x136xf16>
              affine.store %109, %alloca_2[2] : memref<8xf16>
              %110 = memref.load %alloca_0[%89, %arg11, %76] : memref<2x32x136xf16>
              affine.store %110, %alloca_2[3] : memref<8xf16>
              %111 = memref.load %alloca_0[%89, %arg11, %78] : memref<2x32x136xf16>
              affine.store %111, %alloca_2[4] : memref<8xf16>
              %112 = memref.load %alloca_0[%89, %arg11, %80] : memref<2x32x136xf16>
              affine.store %112, %alloca_2[5] : memref<8xf16>
              %113 = memref.load %alloca_0[%89, %arg11, %82] : memref<2x32x136xf16>
              affine.store %113, %alloca_2[6] : memref<8xf16>
              %114 = memref.load %alloca_0[%89, %arg11, %84] : memref<2x32x136xf16>
              affine.store %114, %alloca_2[7] : memref<8xf16>
              affine.for %arg12 = 0 to 16 {
                affine.for %arg13 = 0 to 8 {
                  %115 = affine.load %alloca_3[%arg12] : memref<16xf16>
                  %116 = affine.load %alloca_2[%arg13] : memref<8xf16>
                  %117 = affine.load %alloca_1[%arg12, %arg13] : memref<16x8xf32>
                  %124 = arith.extf %115 : f16 to f32
                  %125 = arith.extf %116 : f16 to f32
                  %118 = func.call @__nv_fmaf(%124, %125, %117) : (f32, f32, f32) -> f32
                  affine.store %118, %alloca_1[%arg12, %arg13] : memref<16x8xf32>
                }
              }
            }
            %90 = arith.index_cast %88 : i32 to index
            affine.for %arg11 = 0 to 32 step 8 {
              %91 = arith.index_cast %arg11 : index to i32
              %92 = arith.addi %32, %91 : i32
              %93 = arith.index_cast %92 : i32 to index
              %94 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg10 * 32 + %arg9 * 4 + %arg8 floordiv 4) * symbol(%1)] : memref<?xf16>
              memref.store %94, %alloca_0[%90, %30, %93] : memref<2x32x136xf16>
              %95 = arith.addi %92, %c1_i32 : i32
              %96 = arith.index_cast %95 : i32 to index
              %97 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg10 * 32 + %arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 1] : memref<?xf16>
              memref.store %97, %alloca_0[%90, %30, %96] : memref<2x32x136xf16>
              %98 = arith.addi %92, %c2_i32 : i32
              %99 = arith.index_cast %98 : i32 to index
              %100 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg10 * 32 + %arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 2] : memref<?xf16>
              memref.store %100, %alloca_0[%90, %30, %99] : memref<2x32x136xf16>
              %101 = arith.addi %92, %c3_i32 : i32
              %102 = arith.index_cast %101 : i32 to index
              %103 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg10 * 32 + %arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 3] : memref<?xf16>
              memref.store %103, %alloca_0[%90, %30, %102] : memref<2x32x136xf16>
              %104 = arith.addi %92, %c4_i32 : i32
              %105 = arith.index_cast %104 : i32 to index
              %106 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg10 * 32 + %arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 4] : memref<?xf16>
              memref.store %106, %alloca_0[%90, %30, %105] : memref<2x32x136xf16>
              %107 = arith.addi %92, %c5_i32 : i32
              %108 = arith.index_cast %107 : i32 to index
              %109 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg10 * 32 + %arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 5] : memref<?xf16>
              memref.store %109, %alloca_0[%90, %30, %108] : memref<2x32x136xf16>
              %110 = arith.addi %92, %c6_i32 : i32
              %111 = arith.index_cast %110 : i32 to index
              %112 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg10 * 32 + %arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 6] : memref<?xf16>
              memref.store %112, %alloca_0[%90, %30, %111] : memref<2x32x136xf16>
              %113 = arith.addi %92, %c7_i32 : i32
              %114 = arith.index_cast %113 : i32 to index
              %115 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 32 - (%arg8 floordiv 4) * 128 + (%arg10 * 32 + %arg9 * 4 + %arg8 floordiv 4) * symbol(%1) + 7] : memref<?xf16>
              memref.store %115, %alloca_0[%90, %30, %114] : memref<2x32x136xf16>
              %116 = affine.load %arg0[%arg11 + %arg10 * 32 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2)] : memref<?xf16>
              affine.store %116, %alloca_4[%arg11] : memref<32xf16>
              %117 = affine.load %arg0[%arg11 + %arg10 * 32 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 1] : memref<?xf16>
              affine.store %117, %alloca_4[%arg11 + 1] : memref<32xf16>
              %118 = affine.load %arg0[%arg11 + %arg10 * 32 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 2] : memref<?xf16>
              affine.store %118, %alloca_4[%arg11 + 2] : memref<32xf16>
              %119 = affine.load %arg0[%arg11 + %arg10 * 32 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 3] : memref<?xf16>
              affine.store %119, %alloca_4[%arg11 + 3] : memref<32xf16>
              %120 = affine.load %arg0[%arg11 + %arg10 * 32 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 4] : memref<?xf16>
              affine.store %120, %alloca_4[%arg11 + 4] : memref<32xf16>
              %121 = affine.load %arg0[%arg11 + %arg10 * 32 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 5] : memref<?xf16>
              affine.store %121, %alloca_4[%arg11 + 5] : memref<32xf16>
              %122 = affine.load %arg0[%arg11 + %arg10 * 32 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 6] : memref<?xf16>
              affine.store %122, %alloca_4[%arg11 + 6] : memref<32xf16>
              %123 = affine.load %arg0[%arg11 + %arg10 * 32 + (%arg7 * 128 + %arg8 + %arg9 * 16) * symbol(%2) + 7] : memref<?xf16>
              affine.store %123, %alloca_4[%arg11 + 7] : memref<32xf16>
            }
            affine.for %arg11 = 0 to 32 {
              %91 = affine.load %alloca_4[%arg11] : memref<32xf16>
              memref.store %91, %alloca[%90, %arg11, %22] : memref<2x32x136xf16>
            }
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          }
          affine.for %arg10 = 0 to 32 {
            %85 = affine.load %alloca[1, %arg10, %arg9 * 16] : memref<2x32x136xf16>
            affine.store %85, %alloca_3[0] : memref<16xf16>
            %86 = affine.load %alloca[1, %arg10, %arg9 * 16 + 1] : memref<2x32x136xf16>
            affine.store %86, %alloca_3[1] : memref<16xf16>
            %87 = affine.load %alloca[1, %arg10, %arg9 * 16 + 2] : memref<2x32x136xf16>
            affine.store %87, %alloca_3[2] : memref<16xf16>
            %88 = affine.load %alloca[1, %arg10, %arg9 * 16 + 3] : memref<2x32x136xf16>
            affine.store %88, %alloca_3[3] : memref<16xf16>
            %89 = affine.load %alloca[1, %arg10, %arg9 * 16 + 4] : memref<2x32x136xf16>
            affine.store %89, %alloca_3[4] : memref<16xf16>
            %90 = affine.load %alloca[1, %arg10, %arg9 * 16 + 5] : memref<2x32x136xf16>
            affine.store %90, %alloca_3[5] : memref<16xf16>
            %91 = affine.load %alloca[1, %arg10, %arg9 * 16 + 6] : memref<2x32x136xf16>
            affine.store %91, %alloca_3[6] : memref<16xf16>
            %92 = affine.load %alloca[1, %arg10, %arg9 * 16 + 7] : memref<2x32x136xf16>
            affine.store %92, %alloca_3[7] : memref<16xf16>
            %93 = affine.load %alloca[1, %arg10, %arg9 * 16 + 8] : memref<2x32x136xf16>
            affine.store %93, %alloca_3[8] : memref<16xf16>
            %94 = affine.load %alloca[1, %arg10, %arg9 * 16 + 9] : memref<2x32x136xf16>
            affine.store %94, %alloca_3[9] : memref<16xf16>
            %95 = affine.load %alloca[1, %arg10, %arg9 * 16 + 10] : memref<2x32x136xf16>
            affine.store %95, %alloca_3[10] : memref<16xf16>
            %96 = affine.load %alloca[1, %arg10, %arg9 * 16 + 11] : memref<2x32x136xf16>
            affine.store %96, %alloca_3[11] : memref<16xf16>
            %97 = affine.load %alloca[1, %arg10, %arg9 * 16 + 12] : memref<2x32x136xf16>
            affine.store %97, %alloca_3[12] : memref<16xf16>
            %98 = affine.load %alloca[1, %arg10, %arg9 * 16 + 13] : memref<2x32x136xf16>
            affine.store %98, %alloca_3[13] : memref<16xf16>
            %99 = affine.load %alloca[1, %arg10, %arg9 * 16 + 14] : memref<2x32x136xf16>
            affine.store %99, %alloca_3[14] : memref<16xf16>
            %100 = affine.load %alloca[1, %arg10, %arg9 * 16 + 15] : memref<2x32x136xf16>
            affine.store %100, %alloca_3[15] : memref<16xf16>
            %101 = affine.load %alloca_0[1, %arg10, %arg8 * 8] : memref<2x32x136xf16>
            affine.store %101, %alloca_2[0] : memref<8xf16>
            %102 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 1] : memref<2x32x136xf16>
            affine.store %102, %alloca_2[1] : memref<8xf16>
            %103 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 2] : memref<2x32x136xf16>
            affine.store %103, %alloca_2[2] : memref<8xf16>
            %104 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 3] : memref<2x32x136xf16>
            affine.store %104, %alloca_2[3] : memref<8xf16>
            %105 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 4] : memref<2x32x136xf16>
            affine.store %105, %alloca_2[4] : memref<8xf16>
            %106 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 5] : memref<2x32x136xf16>
            affine.store %106, %alloca_2[5] : memref<8xf16>
            %107 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 6] : memref<2x32x136xf16>
            affine.store %107, %alloca_2[6] : memref<8xf16>
            %108 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 7] : memref<2x32x136xf16>
            affine.store %108, %alloca_2[7] : memref<8xf16>
            affine.for %arg11 = 0 to 16 {
              affine.for %arg12 = 0 to 8 {
                %109 = affine.load %alloca_3[%arg11] : memref<16xf16>
                %110 = affine.load %alloca_2[%arg12] : memref<8xf16>
                %111 = affine.load %alloca_1[%arg11, %arg12] : memref<16x8xf32>
                %126 = arith.extf %109 : f16 to f32
                %127 = arith.extf %110 : f16 to f32
                %112 = func.call @__nv_fmaf(%126, %127, %111) : (f32, f32, f32) -> f32
                affine.store %112, %alloca_1[%arg11, %arg12] : memref<16x8xf32>
              }
            }
          }
          affine.for %arg10 = 0 to 16 {
            %85 = affine.load %alloca_1[%arg10, 0] : memref<16x8xf32>
            %128 = arith.truncf %85 : f32 to f16
            affine.store %128, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 16) * symbol(%1)] : memref<?xf16>
            %86 = affine.load %alloca_1[%arg10, 1] : memref<16x8xf32>
            %129 = arith.truncf %86 : f32 to f16
            affine.store %129, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 16) * symbol(%1) + 1] : memref<?xf16>
            %87 = affine.load %alloca_1[%arg10, 2] : memref<16x8xf32>
            %130 = arith.truncf %87 : f32 to f16
            affine.store %130, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 16) * symbol(%1) + 2] : memref<?xf16>
            %88 = affine.load %alloca_1[%arg10, 3] : memref<16x8xf32>
            %131 = arith.truncf %88 : f32 to f16
            affine.store %131, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 16) * symbol(%1) + 3] : memref<?xf16>
            %89 = affine.load %alloca_1[%arg10, 4] : memref<16x8xf32>
            %132 = arith.truncf %89 : f32 to f16
            affine.store %132, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 16) * symbol(%1) + 4] : memref<?xf16>
            %90 = affine.load %alloca_1[%arg10, 5] : memref<16x8xf32>
            %133 = arith.truncf %90 : f32 to f16
            affine.store %133, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 16) * symbol(%1) + 5] : memref<?xf16>
            %91 = affine.load %alloca_1[%arg10, 6] : memref<16x8xf32>
            %134 = arith.truncf %91 : f32 to f16
            affine.store %134, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 16) * symbol(%1) + 6] : memref<?xf16>
            %92 = affine.load %alloca_1[%arg10, 7] : memref<16x8xf32>
            %135 = arith.truncf %92 : f32 to f16
            affine.store %135, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 16) * symbol(%1) + 7] : memref<?xf16>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
