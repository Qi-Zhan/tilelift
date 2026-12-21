// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-21). See LICENSES/GPL-3.0.txt.
#set = affine_set<(d0, d1, d2)[s0] : (d0 * 128 + d2 * 8 - s0 + d1 floordiv 2 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_8x8_sliced_k32_f16x8_pack_dbuf_async(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c128_i32 = arith.constant 128 : i32
    %c127_i32 = arith.constant 127 : i32
    %c16 = arith.constant 16 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c7 = arith.constant 7 : index
    %c6 = arith.constant 6 : index
    %c5 = arith.constant 5 : index
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c-128 = arith.constant -128 : index
    %c-32 = arith.constant -32 : index
    %c32 = arith.constant 32 : index
    %c31 = arith.constant 31 : index
    %c-1 = arith.constant -1 : index
    %c8 = arith.constant 8 : index
    %c-1_i32 = arith.constant -1 : i32
    %true = arith.constant true
    %c7_i32 = arith.constant 7 : i32
    %c6_i32 = arith.constant 6 : i32
    %c5_i32 = arith.constant 5 : i32
    %c4_i32 = arith.constant 4 : i32
    %c3_i32 = arith.constant 3 : i32
    %c16_i32 = arith.constant 16 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.index_cast %arg4 : i32 to index
    %2 = arith.addi %arg4, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.addi %arg3, %c127_i32 : i32
    %5 = arith.divsi %4, %c128_i32 : i32
    %6 = arith.index_cast %3 : i32 to index
    %7 = arith.index_cast %5 : i32 to index
    %8 = arith.index_cast %arg5 : i32 to index
    %9 = arith.subi %c-32, %8 : index
    %10 = arith.addi %8, %c31 : index
    %11 = arith.cmpi slt, %10, %c0 : index
    %12 = arith.select %11, %9, %10 : index
    %13 = arith.divsi %12, %c32 : index
    %14 = arith.subi %c-1, %13 : index
    %15 = arith.select %11, %14, %13 : index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%6), symbol(%7)) {
      %alloca = memref.alloca() : memref<2x32x136xf16>
      %alloca_0 = memref.alloca() : memref<2x32x136xf16>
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
        %alloca_4 = memref.alloca() : memref<16xf16>
        %20 = arith.index_cast %arg8 : index to i32
        %21 = arith.index_cast %arg9 : index to i32
        %22 = arith.muli %21, %c8_i32 : i32
        %23 = arith.muli %21, %c16_i32 : i32
        %24 = arith.addi %23, %20 : i32
        %25 = arith.index_cast %24 : i32 to index
        %26 = arith.subi %c-1, %25 : index
        %27 = arith.cmpi slt, %25, %c0 : index
        %28 = arith.select %27, %26, %25 : index
        %29 = arith.divsi %28, %c8 : index
        %30 = arith.subi %c-1, %29 : index
        %31 = arith.select %27, %30, %29 : index
        affine.for %arg10 = 0 to 8 {
          affine.for %arg11 = 0 to 8 {
            affine.store %cst, %alloca_1[%arg10, %arg11] : memref<8x8xf32>
          }
        }
        %32 = arith.divsi %24, %c2_i32 : i32
        %33 = arith.index_cast %32 : i32 to index
        %34 = arith.remsi %24, %c2_i32 : i32
        %35 = arith.cmpi eq, %34, %c0_i32 : i32
        %36 = arith.select %35, %c0_i32, %c16_i32 : i32
        %37 = arith.index_cast %36 : i32 to index
        %38 = arith.divsi %24, %c8_i32 : i32
        %39 = arith.index_cast %38 : i32 to index
        %40 = arith.remsi %24, %c8_i32 : i32
        %41 = arith.muli %40, %c16_i32 : i32
        %42 = arith.addi %18, %32 : i32
        %43 = arith.muli %42, %arg5 : i32
        %44 = arith.index_cast %43 : i32 to index
        %45 = arith.addi %19, %41 : i32
        %46 = affine.if #set(%arg7, %arg8, %arg9)[%0] -> i1 {
          affine.yield %true : i1
        } else {
          %48 = arith.cmpi sge, %45, %arg4 : i32
          affine.yield %48 : i1
        }
        %47 = arith.xori %46, %true : i1
        scf.if %47 {
          %48 = arith.muli %25, %c16 : index
          %49 = arith.muli %31, %c-128 : index
          affine.for %arg10 = 0 to 16 step 8 {
            %81 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg9 * 2 + %arg8 floordiv 8) * symbol(%1)] : memref<?xf16>
            %82 = arith.addi %arg10, %48 : index
            %83 = arith.addi %82, %49 : index
            memref.store %81, %alloca_0[%c0, %39, %83] : memref<2x32x136xf16>
            %84 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 1] : memref<?xf16>
            %85 = arith.addi %83, %c1 : index
            memref.store %84, %alloca_0[%c0, %39, %85] : memref<2x32x136xf16>
            %86 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 2] : memref<?xf16>
            %87 = arith.addi %83, %c2 : index
            memref.store %86, %alloca_0[%c0, %39, %87] : memref<2x32x136xf16>
            %88 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 3] : memref<?xf16>
            %89 = arith.addi %83, %c3 : index
            memref.store %88, %alloca_0[%c0, %39, %89] : memref<2x32x136xf16>
            %90 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 4] : memref<?xf16>
            %91 = arith.addi %83, %c4 : index
            memref.store %90, %alloca_0[%c0, %39, %91] : memref<2x32x136xf16>
            %92 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 5] : memref<?xf16>
            %93 = arith.addi %83, %c5 : index
            memref.store %92, %alloca_0[%c0, %39, %93] : memref<2x32x136xf16>
            %94 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 6] : memref<?xf16>
            %95 = arith.addi %83, %c6 : index
            memref.store %94, %alloca_0[%c0, %39, %95] : memref<2x32x136xf16>
            %96 = affine.load %arg1[%arg10 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 7] : memref<?xf16>
            %97 = arith.addi %83, %c7 : index
            memref.store %96, %alloca_0[%c0, %39, %97] : memref<2x32x136xf16>
            %98 = arith.addi %arg10, %44 : index
            %99 = arith.addi %98, %37 : index
            %100 = memref.load %arg0[%99] : memref<?xf16>
            affine.store %100, %alloca_4[%arg10] : memref<16xf16>
            %101 = arith.addi %99, %c1 : index
            %102 = memref.load %arg0[%101] : memref<?xf16>
            affine.store %102, %alloca_4[%arg10 + 1] : memref<16xf16>
            %103 = arith.addi %99, %c2 : index
            %104 = memref.load %arg0[%103] : memref<?xf16>
            affine.store %104, %alloca_4[%arg10 + 2] : memref<16xf16>
            %105 = arith.addi %99, %c3 : index
            %106 = memref.load %arg0[%105] : memref<?xf16>
            affine.store %106, %alloca_4[%arg10 + 3] : memref<16xf16>
            %107 = arith.addi %99, %c4 : index
            %108 = memref.load %arg0[%107] : memref<?xf16>
            affine.store %108, %alloca_4[%arg10 + 4] : memref<16xf16>
            %109 = arith.addi %99, %c5 : index
            %110 = memref.load %arg0[%109] : memref<?xf16>
            affine.store %110, %alloca_4[%arg10 + 5] : memref<16xf16>
            %111 = arith.addi %99, %c6 : index
            %112 = memref.load %arg0[%111] : memref<?xf16>
            affine.store %112, %alloca_4[%arg10 + 6] : memref<16xf16>
            %113 = arith.addi %99, %c7 : index
            %114 = memref.load %arg0[%113] : memref<?xf16>
            affine.store %114, %alloca_4[%arg10 + 7] : memref<16xf16>
          }
          affine.for %arg10 = 0 to 16 {
            %81 = affine.load %alloca_4[%arg10] : memref<16xf16>
            %82 = arith.addi %arg10, %37 : index
            memref.store %81, %alloca[%c0, %82, %33] : memref<2x32x136xf16>
          }
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          %50 = arith.index_cast %22 : i32 to index
          %51 = arith.addi %22, %c1_i32 : i32
          %52 = arith.index_cast %51 : i32 to index
          %53 = arith.addi %22, %c2_i32 : i32
          %54 = arith.index_cast %53 : i32 to index
          %55 = arith.addi %22, %c3_i32 : i32
          %56 = arith.index_cast %55 : i32 to index
          %57 = arith.addi %22, %c4_i32 : i32
          %58 = arith.index_cast %57 : i32 to index
          %59 = arith.addi %22, %c5_i32 : i32
          %60 = arith.index_cast %59 : i32 to index
          %61 = arith.addi %22, %c6_i32 : i32
          %62 = arith.index_cast %61 : i32 to index
          %63 = arith.addi %22, %c7_i32 : i32
          %64 = arith.index_cast %63 : i32 to index
          %65 = arith.muli %20, %c8_i32 : i32
          %66 = arith.index_cast %65 : i32 to index
          %67 = arith.addi %65, %c1_i32 : i32
          %68 = arith.index_cast %67 : i32 to index
          %69 = arith.addi %65, %c2_i32 : i32
          %70 = arith.index_cast %69 : i32 to index
          %71 = arith.addi %65, %c3_i32 : i32
          %72 = arith.index_cast %71 : i32 to index
          %73 = arith.addi %65, %c4_i32 : i32
          %74 = arith.index_cast %73 : i32 to index
          %75 = arith.addi %65, %c5_i32 : i32
          %76 = arith.index_cast %75 : i32 to index
          %77 = arith.addi %65, %c6_i32 : i32
          %78 = arith.index_cast %77 : i32 to index
          %79 = arith.addi %65, %c7_i32 : i32
          %80 = arith.index_cast %79 : i32 to index
          affine.for %arg10 = 1 to %15 {
            %81 = arith.index_cast %arg10 : index to i32
            %82 = arith.addi %81, %c-1_i32 : i32
            %83 = arith.andi %82, %c1_i32 : i32
            %84 = arith.andi %81, %c1_i32 : i32
            %85 = arith.index_cast %83 : i32 to index
            affine.for %arg11 = 0 to 32 {
              %88 = memref.load %alloca[%85, %arg11, %50] : memref<2x32x136xf16>
              affine.store %88, %alloca_3[0] : memref<8xf16>
              %89 = memref.load %alloca[%85, %arg11, %52] : memref<2x32x136xf16>
              affine.store %89, %alloca_3[1] : memref<8xf16>
              %90 = memref.load %alloca[%85, %arg11, %54] : memref<2x32x136xf16>
              affine.store %90, %alloca_3[2] : memref<8xf16>
              %91 = memref.load %alloca[%85, %arg11, %56] : memref<2x32x136xf16>
              affine.store %91, %alloca_3[3] : memref<8xf16>
              %92 = memref.load %alloca[%85, %arg11, %58] : memref<2x32x136xf16>
              affine.store %92, %alloca_3[4] : memref<8xf16>
              %93 = memref.load %alloca[%85, %arg11, %60] : memref<2x32x136xf16>
              affine.store %93, %alloca_3[5] : memref<8xf16>
              %94 = memref.load %alloca[%85, %arg11, %62] : memref<2x32x136xf16>
              affine.store %94, %alloca_3[6] : memref<8xf16>
              %95 = memref.load %alloca[%85, %arg11, %64] : memref<2x32x136xf16>
              affine.store %95, %alloca_3[7] : memref<8xf16>
              %96 = memref.load %alloca_0[%85, %arg11, %66] : memref<2x32x136xf16>
              affine.store %96, %alloca_2[0] : memref<8xf16>
              %97 = memref.load %alloca_0[%85, %arg11, %68] : memref<2x32x136xf16>
              affine.store %97, %alloca_2[1] : memref<8xf16>
              %98 = memref.load %alloca_0[%85, %arg11, %70] : memref<2x32x136xf16>
              affine.store %98, %alloca_2[2] : memref<8xf16>
              %99 = memref.load %alloca_0[%85, %arg11, %72] : memref<2x32x136xf16>
              affine.store %99, %alloca_2[3] : memref<8xf16>
              %100 = memref.load %alloca_0[%85, %arg11, %74] : memref<2x32x136xf16>
              affine.store %100, %alloca_2[4] : memref<8xf16>
              %101 = memref.load %alloca_0[%85, %arg11, %76] : memref<2x32x136xf16>
              affine.store %101, %alloca_2[5] : memref<8xf16>
              %102 = memref.load %alloca_0[%85, %arg11, %78] : memref<2x32x136xf16>
              affine.store %102, %alloca_2[6] : memref<8xf16>
              %103 = memref.load %alloca_0[%85, %arg11, %80] : memref<2x32x136xf16>
              affine.store %103, %alloca_2[7] : memref<8xf16>
              affine.for %arg12 = 0 to 8 {
                affine.for %arg13 = 0 to 8 {
                  %104 = affine.load %alloca_3[%arg12] : memref<8xf16>
                  %105 = affine.load %alloca_2[%arg13] : memref<8xf16>
                  %106 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                  %131 = arith.extf %104 : f16 to f32
                  %132 = arith.extf %105 : f16 to f32
                  %107 = func.call @__nv_fmaf(%131, %132, %106) : (f32, f32, f32) -> f32
                  affine.store %107, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                }
              }
            }
            %86 = arith.index_cast %84 : i32 to index
            %87 = arith.muli %arg10, %c32 : index
            affine.for %arg11 = 0 to 16 step 8 {
              %88 = arith.index_cast %arg11 : index to i32
              %89 = arith.addi %41, %88 : i32
              %90 = arith.index_cast %89 : i32 to index
              %91 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg10 * 32 + %arg9 * 2 + %arg8 floordiv 8) * symbol(%1)] : memref<?xf16>
              memref.store %91, %alloca_0[%86, %39, %90] : memref<2x32x136xf16>
              %92 = arith.addi %89, %c1_i32 : i32
              %93 = arith.index_cast %92 : i32 to index
              %94 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg10 * 32 + %arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 1] : memref<?xf16>
              memref.store %94, %alloca_0[%86, %39, %93] : memref<2x32x136xf16>
              %95 = arith.addi %89, %c2_i32 : i32
              %96 = arith.index_cast %95 : i32 to index
              %97 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg10 * 32 + %arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 2] : memref<?xf16>
              memref.store %97, %alloca_0[%86, %39, %96] : memref<2x32x136xf16>
              %98 = arith.addi %89, %c3_i32 : i32
              %99 = arith.index_cast %98 : i32 to index
              %100 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg10 * 32 + %arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 3] : memref<?xf16>
              memref.store %100, %alloca_0[%86, %39, %99] : memref<2x32x136xf16>
              %101 = arith.addi %89, %c4_i32 : i32
              %102 = arith.index_cast %101 : i32 to index
              %103 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg10 * 32 + %arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 4] : memref<?xf16>
              memref.store %103, %alloca_0[%86, %39, %102] : memref<2x32x136xf16>
              %104 = arith.addi %89, %c5_i32 : i32
              %105 = arith.index_cast %104 : i32 to index
              %106 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg10 * 32 + %arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 5] : memref<?xf16>
              memref.store %106, %alloca_0[%86, %39, %105] : memref<2x32x136xf16>
              %107 = arith.addi %89, %c6_i32 : i32
              %108 = arith.index_cast %107 : i32 to index
              %109 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg10 * 32 + %arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 6] : memref<?xf16>
              memref.store %109, %alloca_0[%86, %39, %108] : memref<2x32x136xf16>
              %110 = arith.addi %89, %c7_i32 : i32
              %111 = arith.index_cast %110 : i32 to index
              %112 = affine.load %arg1[%arg11 + %arg6 * 128 + %arg8 * 16 - (%arg8 floordiv 8) * 128 + (%arg10 * 32 + %arg9 * 2 + %arg8 floordiv 8) * symbol(%1) + 7] : memref<?xf16>
              memref.store %112, %alloca_0[%86, %39, %111] : memref<2x32x136xf16>
              %113 = arith.addi %arg11, %87 : index
              %114 = arith.addi %113, %44 : index
              %115 = arith.addi %114, %37 : index
              %116 = memref.load %arg0[%115] : memref<?xf16>
              affine.store %116, %alloca_4[%arg11] : memref<16xf16>
              %117 = arith.addi %115, %c1 : index
              %118 = memref.load %arg0[%117] : memref<?xf16>
              affine.store %118, %alloca_4[%arg11 + 1] : memref<16xf16>
              %119 = arith.addi %115, %c2 : index
              %120 = memref.load %arg0[%119] : memref<?xf16>
              affine.store %120, %alloca_4[%arg11 + 2] : memref<16xf16>
              %121 = arith.addi %115, %c3 : index
              %122 = memref.load %arg0[%121] : memref<?xf16>
              affine.store %122, %alloca_4[%arg11 + 3] : memref<16xf16>
              %123 = arith.addi %115, %c4 : index
              %124 = memref.load %arg0[%123] : memref<?xf16>
              affine.store %124, %alloca_4[%arg11 + 4] : memref<16xf16>
              %125 = arith.addi %115, %c5 : index
              %126 = memref.load %arg0[%125] : memref<?xf16>
              affine.store %126, %alloca_4[%arg11 + 5] : memref<16xf16>
              %127 = arith.addi %115, %c6 : index
              %128 = memref.load %arg0[%127] : memref<?xf16>
              affine.store %128, %alloca_4[%arg11 + 6] : memref<16xf16>
              %129 = arith.addi %115, %c7 : index
              %130 = memref.load %arg0[%129] : memref<?xf16>
              affine.store %130, %alloca_4[%arg11 + 7] : memref<16xf16>
            }
            affine.for %arg11 = 0 to 16 {
              %88 = arith.index_cast %arg11 : index to i32
              %89 = arith.addi %36, %88 : i32
              %90 = arith.index_cast %89 : i32 to index
              %91 = affine.load %alloca_4[%arg11] : memref<16xf16>
              memref.store %91, %alloca[%86, %90, %33] : memref<2x32x136xf16>
            }
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          }
          affine.for %arg10 = 0 to 32 {
            %81 = affine.load %alloca[1, %arg10, %arg9 * 8] : memref<2x32x136xf16>
            affine.store %81, %alloca_3[0] : memref<8xf16>
            %82 = affine.load %alloca[1, %arg10, %arg9 * 8 + 1] : memref<2x32x136xf16>
            affine.store %82, %alloca_3[1] : memref<8xf16>
            %83 = affine.load %alloca[1, %arg10, %arg9 * 8 + 2] : memref<2x32x136xf16>
            affine.store %83, %alloca_3[2] : memref<8xf16>
            %84 = affine.load %alloca[1, %arg10, %arg9 * 8 + 3] : memref<2x32x136xf16>
            affine.store %84, %alloca_3[3] : memref<8xf16>
            %85 = affine.load %alloca[1, %arg10, %arg9 * 8 + 4] : memref<2x32x136xf16>
            affine.store %85, %alloca_3[4] : memref<8xf16>
            %86 = affine.load %alloca[1, %arg10, %arg9 * 8 + 5] : memref<2x32x136xf16>
            affine.store %86, %alloca_3[5] : memref<8xf16>
            %87 = affine.load %alloca[1, %arg10, %arg9 * 8 + 6] : memref<2x32x136xf16>
            affine.store %87, %alloca_3[6] : memref<8xf16>
            %88 = affine.load %alloca[1, %arg10, %arg9 * 8 + 7] : memref<2x32x136xf16>
            affine.store %88, %alloca_3[7] : memref<8xf16>
            %89 = affine.load %alloca_0[1, %arg10, %arg8 * 8] : memref<2x32x136xf16>
            affine.store %89, %alloca_2[0] : memref<8xf16>
            %90 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 1] : memref<2x32x136xf16>
            affine.store %90, %alloca_2[1] : memref<8xf16>
            %91 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 2] : memref<2x32x136xf16>
            affine.store %91, %alloca_2[2] : memref<8xf16>
            %92 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 3] : memref<2x32x136xf16>
            affine.store %92, %alloca_2[3] : memref<8xf16>
            %93 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 4] : memref<2x32x136xf16>
            affine.store %93, %alloca_2[4] : memref<8xf16>
            %94 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 5] : memref<2x32x136xf16>
            affine.store %94, %alloca_2[5] : memref<8xf16>
            %95 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 6] : memref<2x32x136xf16>
            affine.store %95, %alloca_2[6] : memref<8xf16>
            %96 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 7] : memref<2x32x136xf16>
            affine.store %96, %alloca_2[7] : memref<8xf16>
            affine.for %arg11 = 0 to 8 {
              affine.for %arg12 = 0 to 8 {
                %97 = affine.load %alloca_3[%arg11] : memref<8xf16>
                %98 = affine.load %alloca_2[%arg12] : memref<8xf16>
                %99 = affine.load %alloca_1[%arg11, %arg12] : memref<8x8xf32>
                %133 = arith.extf %97 : f16 to f32
                %134 = arith.extf %98 : f16 to f32
                %100 = func.call @__nv_fmaf(%133, %134, %99) : (f32, f32, f32) -> f32
                affine.store %100, %alloca_1[%arg11, %arg12] : memref<8x8xf32>
              }
            }
          }
          affine.for %arg10 = 0 to 8 {
            %81 = affine.load %alloca_1[%arg10, 0] : memref<8x8xf32>
            %135 = arith.truncf %81 : f32 to f16
            affine.store %135, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1)] : memref<?xf16>
            %82 = affine.load %alloca_1[%arg10, 1] : memref<8x8xf32>
            %136 = arith.truncf %82 : f32 to f16
            affine.store %136, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 1] : memref<?xf16>
            %83 = affine.load %alloca_1[%arg10, 2] : memref<8x8xf32>
            %137 = arith.truncf %83 : f32 to f16
            affine.store %137, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 2] : memref<?xf16>
            %84 = affine.load %alloca_1[%arg10, 3] : memref<8x8xf32>
            %138 = arith.truncf %84 : f32 to f16
            affine.store %138, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 3] : memref<?xf16>
            %85 = affine.load %alloca_1[%arg10, 4] : memref<8x8xf32>
            %139 = arith.truncf %85 : f32 to f16
            affine.store %139, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 4] : memref<?xf16>
            %86 = affine.load %alloca_1[%arg10, 5] : memref<8x8xf32>
            %140 = arith.truncf %86 : f32 to f16
            affine.store %140, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 5] : memref<?xf16>
            %87 = affine.load %alloca_1[%arg10, 6] : memref<8x8xf32>
            %141 = arith.truncf %87 : f32 to f16
            affine.store %141, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 6] : memref<?xf16>
            %88 = affine.load %alloca_1[%arg10, 7] : memref<8x8xf32>
            %142 = arith.truncf %88 : f32 to f16
            affine.store %142, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 7] : memref<?xf16>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
