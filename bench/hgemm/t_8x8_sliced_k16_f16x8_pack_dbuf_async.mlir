// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-21). See LICENSES/GPL-3.0.txt.
#set = affine_set<(d0, d1, d2)[s0] : (d0 * 128 + d2 * 8 - s0 + d1 floordiv 2 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_8x8_sliced_k16_f16x8_pack_dbuf_async(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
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
    %c8 = arith.constant 8 : index
    %c-16 = arith.constant -16 : index
    %c15 = arith.constant 15 : index
    %c-1 = arith.constant -1 : index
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
    %9 = arith.subi %c-16, %8 : index
    %10 = arith.addi %8, %c15 : index
    %11 = arith.cmpi slt, %10, %c0 : index
    %12 = arith.select %11, %9, %10 : index
    %13 = arith.divsi %12, %c16 : index
    %14 = arith.subi %c-1, %13 : index
    %15 = arith.select %11, %14, %13 : index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%6), symbol(%7)) {
      %alloca = memref.alloca() : memref<2x16x136xf16>
      %alloca_0 = memref.alloca() : memref<2x16x136xf16>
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
        %alloca_4 = memref.alloca() : memref<8xf16>
        %20 = arith.index_cast %arg8 : index to i32
        %21 = arith.index_cast %arg9 : index to i32
        %22 = arith.muli %21, %c8_i32 : i32
        %23 = arith.muli %21, %c16_i32 : i32
        %24 = arith.addi %23, %20 : i32
        %25 = arith.index_cast %24 : i32 to index
        %26 = arith.subi %c-1, %25 : index
        %27 = arith.cmpi slt, %25, %c0 : index
        %28 = arith.select %27, %26, %25 : index
        %29 = arith.divsi %28, %c16 : index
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
        %36 = arith.select %35, %c0_i32, %c8_i32 : i32
        %37 = arith.index_cast %36 : i32 to index
        %38 = arith.divsi %24, %c16_i32 : i32
        %39 = arith.index_cast %38 : i32 to index
        %40 = arith.remsi %24, %c16_i32 : i32
        %41 = arith.muli %40, %c8_i32 : i32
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
          %48 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg9 + %arg8 floordiv 16) * symbol(%1)] : memref<?xf16>
          %49 = arith.muli %25, %c8 : index
          %50 = arith.muli %31, %c-128 : index
          %51 = arith.addi %49, %50 : index
          memref.store %48, %alloca_0[%c0, %39, %51] : memref<2x16x136xf16>
          %52 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg9 + %arg8 floordiv 16) * symbol(%1) + 1] : memref<?xf16>
          %53 = arith.addi %51, %c1 : index
          memref.store %52, %alloca_0[%c0, %39, %53] : memref<2x16x136xf16>
          %54 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg9 + %arg8 floordiv 16) * symbol(%1) + 2] : memref<?xf16>
          %55 = arith.addi %51, %c2 : index
          memref.store %54, %alloca_0[%c0, %39, %55] : memref<2x16x136xf16>
          %56 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg9 + %arg8 floordiv 16) * symbol(%1) + 3] : memref<?xf16>
          %57 = arith.addi %51, %c3 : index
          memref.store %56, %alloca_0[%c0, %39, %57] : memref<2x16x136xf16>
          %58 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg9 + %arg8 floordiv 16) * symbol(%1) + 4] : memref<?xf16>
          %59 = arith.addi %51, %c4 : index
          memref.store %58, %alloca_0[%c0, %39, %59] : memref<2x16x136xf16>
          %60 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg9 + %arg8 floordiv 16) * symbol(%1) + 5] : memref<?xf16>
          %61 = arith.addi %51, %c5 : index
          memref.store %60, %alloca_0[%c0, %39, %61] : memref<2x16x136xf16>
          %62 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg9 + %arg8 floordiv 16) * symbol(%1) + 6] : memref<?xf16>
          %63 = arith.addi %51, %c6 : index
          memref.store %62, %alloca_0[%c0, %39, %63] : memref<2x16x136xf16>
          %64 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg9 + %arg8 floordiv 16) * symbol(%1) + 7] : memref<?xf16>
          %65 = arith.addi %51, %c7 : index
          memref.store %64, %alloca_0[%c0, %39, %65] : memref<2x16x136xf16>
          %66 = arith.addi %44, %37 : index
          %67 = memref.load %arg0[%66] : memref<?xf16>
          affine.store %67, %alloca_4[0] : memref<8xf16>
          %68 = arith.addi %66, %c1 : index
          %69 = memref.load %arg0[%68] : memref<?xf16>
          affine.store %69, %alloca_4[1] : memref<8xf16>
          %70 = arith.addi %66, %c2 : index
          %71 = memref.load %arg0[%70] : memref<?xf16>
          affine.store %71, %alloca_4[2] : memref<8xf16>
          %72 = arith.addi %66, %c3 : index
          %73 = memref.load %arg0[%72] : memref<?xf16>
          affine.store %73, %alloca_4[3] : memref<8xf16>
          %74 = arith.addi %66, %c4 : index
          %75 = memref.load %arg0[%74] : memref<?xf16>
          affine.store %75, %alloca_4[4] : memref<8xf16>
          %76 = arith.addi %66, %c5 : index
          %77 = memref.load %arg0[%76] : memref<?xf16>
          affine.store %77, %alloca_4[5] : memref<8xf16>
          %78 = arith.addi %66, %c6 : index
          %79 = memref.load %arg0[%78] : memref<?xf16>
          affine.store %79, %alloca_4[6] : memref<8xf16>
          %80 = arith.addi %66, %c7 : index
          %81 = memref.load %arg0[%80] : memref<?xf16>
          affine.store %81, %alloca_4[7] : memref<8xf16>
          affine.for %arg10 = 0 to 8 {
            %128 = affine.load %alloca_4[%arg10] : memref<8xf16>
            %129 = arith.addi %arg10, %37 : index
            memref.store %128, %alloca[%c0, %129, %33] : memref<2x16x136xf16>
          }
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          %82 = arith.index_cast %22 : i32 to index
          %83 = arith.addi %22, %c1_i32 : i32
          %84 = arith.index_cast %83 : i32 to index
          %85 = arith.addi %22, %c2_i32 : i32
          %86 = arith.index_cast %85 : i32 to index
          %87 = arith.addi %22, %c3_i32 : i32
          %88 = arith.index_cast %87 : i32 to index
          %89 = arith.addi %22, %c4_i32 : i32
          %90 = arith.index_cast %89 : i32 to index
          %91 = arith.addi %22, %c5_i32 : i32
          %92 = arith.index_cast %91 : i32 to index
          %93 = arith.addi %22, %c6_i32 : i32
          %94 = arith.index_cast %93 : i32 to index
          %95 = arith.addi %22, %c7_i32 : i32
          %96 = arith.index_cast %95 : i32 to index
          %97 = arith.muli %20, %c8_i32 : i32
          %98 = arith.index_cast %97 : i32 to index
          %99 = arith.addi %97, %c1_i32 : i32
          %100 = arith.index_cast %99 : i32 to index
          %101 = arith.addi %97, %c2_i32 : i32
          %102 = arith.index_cast %101 : i32 to index
          %103 = arith.addi %97, %c3_i32 : i32
          %104 = arith.index_cast %103 : i32 to index
          %105 = arith.addi %97, %c4_i32 : i32
          %106 = arith.index_cast %105 : i32 to index
          %107 = arith.addi %97, %c5_i32 : i32
          %108 = arith.index_cast %107 : i32 to index
          %109 = arith.addi %97, %c6_i32 : i32
          %110 = arith.index_cast %109 : i32 to index
          %111 = arith.addi %97, %c7_i32 : i32
          %112 = arith.index_cast %111 : i32 to index
          %113 = arith.index_cast %41 : i32 to index
          %114 = arith.addi %41, %c1_i32 : i32
          %115 = arith.index_cast %114 : i32 to index
          %116 = arith.addi %41, %c2_i32 : i32
          %117 = arith.index_cast %116 : i32 to index
          %118 = arith.addi %41, %c3_i32 : i32
          %119 = arith.index_cast %118 : i32 to index
          %120 = arith.addi %41, %c4_i32 : i32
          %121 = arith.index_cast %120 : i32 to index
          %122 = arith.addi %41, %c5_i32 : i32
          %123 = arith.index_cast %122 : i32 to index
          %124 = arith.addi %41, %c6_i32 : i32
          %125 = arith.index_cast %124 : i32 to index
          %126 = arith.addi %41, %c7_i32 : i32
          %127 = arith.index_cast %126 : i32 to index
          affine.for %arg10 = 1 to %15 {
            %128 = arith.index_cast %arg10 : index to i32
            %129 = arith.addi %128, %c-1_i32 : i32
            %130 = arith.andi %129, %c1_i32 : i32
            %131 = arith.andi %128, %c1_i32 : i32
            %132 = arith.muli %arg10, %c16 : index
            %133 = arith.addi %132, %44 : index
            %134 = arith.addi %133, %37 : index
            %135 = memref.load %arg0[%134] : memref<?xf16>
            affine.store %135, %alloca_4[0] : memref<8xf16>
            %136 = arith.addi %134, %c1 : index
            %137 = memref.load %arg0[%136] : memref<?xf16>
            affine.store %137, %alloca_4[1] : memref<8xf16>
            %138 = arith.addi %134, %c2 : index
            %139 = memref.load %arg0[%138] : memref<?xf16>
            affine.store %139, %alloca_4[2] : memref<8xf16>
            %140 = arith.addi %134, %c3 : index
            %141 = memref.load %arg0[%140] : memref<?xf16>
            affine.store %141, %alloca_4[3] : memref<8xf16>
            %142 = arith.addi %134, %c4 : index
            %143 = memref.load %arg0[%142] : memref<?xf16>
            affine.store %143, %alloca_4[4] : memref<8xf16>
            %144 = arith.addi %134, %c5 : index
            %145 = memref.load %arg0[%144] : memref<?xf16>
            affine.store %145, %alloca_4[5] : memref<8xf16>
            %146 = arith.addi %134, %c6 : index
            %147 = memref.load %arg0[%146] : memref<?xf16>
            affine.store %147, %alloca_4[6] : memref<8xf16>
            %148 = arith.addi %134, %c7 : index
            %149 = memref.load %arg0[%148] : memref<?xf16>
            affine.store %149, %alloca_4[7] : memref<8xf16>
            %150 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg10 * 16 + %arg9 + %arg8 floordiv 16) * symbol(%1)] : memref<?xf16>
            %151 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg10 * 16 + %arg9 + %arg8 floordiv 16) * symbol(%1) + 1] : memref<?xf16>
            %152 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg10 * 16 + %arg9 + %arg8 floordiv 16) * symbol(%1) + 2] : memref<?xf16>
            %153 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg10 * 16 + %arg9 + %arg8 floordiv 16) * symbol(%1) + 3] : memref<?xf16>
            %154 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg10 * 16 + %arg9 + %arg8 floordiv 16) * symbol(%1) + 4] : memref<?xf16>
            %155 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg10 * 16 + %arg9 + %arg8 floordiv 16) * symbol(%1) + 5] : memref<?xf16>
            %156 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg10 * 16 + %arg9 + %arg8 floordiv 16) * symbol(%1) + 6] : memref<?xf16>
            %157 = affine.load %arg1[%arg6 * 128 + %arg8 * 8 - (%arg8 floordiv 16) * 128 + (%arg10 * 16 + %arg9 + %arg8 floordiv 16) * symbol(%1) + 7] : memref<?xf16>
            %158 = arith.index_cast %130 : i32 to index
            affine.for %arg11 = 0 to 16 {
              %160 = memref.load %alloca[%158, %arg11, %82] : memref<2x16x136xf16>
              affine.store %160, %alloca_3[0] : memref<8xf16>
              %161 = memref.load %alloca[%158, %arg11, %84] : memref<2x16x136xf16>
              affine.store %161, %alloca_3[1] : memref<8xf16>
              %162 = memref.load %alloca[%158, %arg11, %86] : memref<2x16x136xf16>
              affine.store %162, %alloca_3[2] : memref<8xf16>
              %163 = memref.load %alloca[%158, %arg11, %88] : memref<2x16x136xf16>
              affine.store %163, %alloca_3[3] : memref<8xf16>
              %164 = memref.load %alloca[%158, %arg11, %90] : memref<2x16x136xf16>
              affine.store %164, %alloca_3[4] : memref<8xf16>
              %165 = memref.load %alloca[%158, %arg11, %92] : memref<2x16x136xf16>
              affine.store %165, %alloca_3[5] : memref<8xf16>
              %166 = memref.load %alloca[%158, %arg11, %94] : memref<2x16x136xf16>
              affine.store %166, %alloca_3[6] : memref<8xf16>
              %167 = memref.load %alloca[%158, %arg11, %96] : memref<2x16x136xf16>
              affine.store %167, %alloca_3[7] : memref<8xf16>
              %168 = memref.load %alloca_0[%158, %arg11, %98] : memref<2x16x136xf16>
              affine.store %168, %alloca_2[0] : memref<8xf16>
              %169 = memref.load %alloca_0[%158, %arg11, %100] : memref<2x16x136xf16>
              affine.store %169, %alloca_2[1] : memref<8xf16>
              %170 = memref.load %alloca_0[%158, %arg11, %102] : memref<2x16x136xf16>
              affine.store %170, %alloca_2[2] : memref<8xf16>
              %171 = memref.load %alloca_0[%158, %arg11, %104] : memref<2x16x136xf16>
              affine.store %171, %alloca_2[3] : memref<8xf16>
              %172 = memref.load %alloca_0[%158, %arg11, %106] : memref<2x16x136xf16>
              affine.store %172, %alloca_2[4] : memref<8xf16>
              %173 = memref.load %alloca_0[%158, %arg11, %108] : memref<2x16x136xf16>
              affine.store %173, %alloca_2[5] : memref<8xf16>
              %174 = memref.load %alloca_0[%158, %arg11, %110] : memref<2x16x136xf16>
              affine.store %174, %alloca_2[6] : memref<8xf16>
              %175 = memref.load %alloca_0[%158, %arg11, %112] : memref<2x16x136xf16>
              affine.store %175, %alloca_2[7] : memref<8xf16>
              affine.for %arg12 = 0 to 8 {
                affine.for %arg13 = 0 to 8 {
                  %176 = affine.load %alloca_3[%arg12] : memref<8xf16>
                  %177 = affine.load %alloca_2[%arg13] : memref<8xf16>
                  %178 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                  %180 = arith.extf %176 : f16 to f32
                  %181 = arith.extf %177 : f16 to f32
                  %179 = func.call @__nv_fmaf(%180, %181, %178) : (f32, f32, f32) -> f32
                  affine.store %179, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                }
              }
            }
            %159 = arith.index_cast %131 : i32 to index
            affine.for %arg11 = 0 to 8 {
              %160 = arith.index_cast %arg11 : index to i32
              %161 = arith.addi %36, %160 : i32
              %162 = arith.index_cast %161 : i32 to index
              %163 = affine.load %alloca_4[%arg11] : memref<8xf16>
              memref.store %163, %alloca[%159, %162, %33] : memref<2x16x136xf16>
            }
            memref.store %150, %alloca_0[%159, %39, %113] : memref<2x16x136xf16>
            memref.store %151, %alloca_0[%159, %39, %115] : memref<2x16x136xf16>
            memref.store %152, %alloca_0[%159, %39, %117] : memref<2x16x136xf16>
            memref.store %153, %alloca_0[%159, %39, %119] : memref<2x16x136xf16>
            memref.store %154, %alloca_0[%159, %39, %121] : memref<2x16x136xf16>
            memref.store %155, %alloca_0[%159, %39, %123] : memref<2x16x136xf16>
            memref.store %156, %alloca_0[%159, %39, %125] : memref<2x16x136xf16>
            memref.store %157, %alloca_0[%159, %39, %127] : memref<2x16x136xf16>
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          }
          affine.for %arg10 = 0 to 16 {
            %128 = affine.load %alloca[1, %arg10, %arg9 * 8] : memref<2x16x136xf16>
            affine.store %128, %alloca_3[0] : memref<8xf16>
            %129 = affine.load %alloca[1, %arg10, %arg9 * 8 + 1] : memref<2x16x136xf16>
            affine.store %129, %alloca_3[1] : memref<8xf16>
            %130 = affine.load %alloca[1, %arg10, %arg9 * 8 + 2] : memref<2x16x136xf16>
            affine.store %130, %alloca_3[2] : memref<8xf16>
            %131 = affine.load %alloca[1, %arg10, %arg9 * 8 + 3] : memref<2x16x136xf16>
            affine.store %131, %alloca_3[3] : memref<8xf16>
            %132 = affine.load %alloca[1, %arg10, %arg9 * 8 + 4] : memref<2x16x136xf16>
            affine.store %132, %alloca_3[4] : memref<8xf16>
            %133 = affine.load %alloca[1, %arg10, %arg9 * 8 + 5] : memref<2x16x136xf16>
            affine.store %133, %alloca_3[5] : memref<8xf16>
            %134 = affine.load %alloca[1, %arg10, %arg9 * 8 + 6] : memref<2x16x136xf16>
            affine.store %134, %alloca_3[6] : memref<8xf16>
            %135 = affine.load %alloca[1, %arg10, %arg9 * 8 + 7] : memref<2x16x136xf16>
            affine.store %135, %alloca_3[7] : memref<8xf16>
            %136 = affine.load %alloca_0[1, %arg10, %arg8 * 8] : memref<2x16x136xf16>
            affine.store %136, %alloca_2[0] : memref<8xf16>
            %137 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 1] : memref<2x16x136xf16>
            affine.store %137, %alloca_2[1] : memref<8xf16>
            %138 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 2] : memref<2x16x136xf16>
            affine.store %138, %alloca_2[2] : memref<8xf16>
            %139 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 3] : memref<2x16x136xf16>
            affine.store %139, %alloca_2[3] : memref<8xf16>
            %140 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 4] : memref<2x16x136xf16>
            affine.store %140, %alloca_2[4] : memref<8xf16>
            %141 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 5] : memref<2x16x136xf16>
            affine.store %141, %alloca_2[5] : memref<8xf16>
            %142 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 6] : memref<2x16x136xf16>
            affine.store %142, %alloca_2[6] : memref<8xf16>
            %143 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 7] : memref<2x16x136xf16>
            affine.store %143, %alloca_2[7] : memref<8xf16>
            affine.for %arg11 = 0 to 8 {
              affine.for %arg12 = 0 to 8 {
                %144 = affine.load %alloca_3[%arg11] : memref<8xf16>
                %145 = affine.load %alloca_2[%arg12] : memref<8xf16>
                %146 = affine.load %alloca_1[%arg11, %arg12] : memref<8x8xf32>
                %182 = arith.extf %144 : f16 to f32
                %183 = arith.extf %145 : f16 to f32
                %147 = func.call @__nv_fmaf(%182, %183, %146) : (f32, f32, f32) -> f32
                affine.store %147, %alloca_1[%arg11, %arg12] : memref<8x8xf32>
              }
            }
          }
          affine.for %arg10 = 0 to 8 {
            %128 = affine.load %alloca_1[%arg10, 0] : memref<8x8xf32>
            %184 = arith.truncf %128 : f32 to f16
            affine.store %184, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1)] : memref<?xf16>
            %129 = affine.load %alloca_1[%arg10, 1] : memref<8x8xf32>
            %185 = arith.truncf %129 : f32 to f16
            affine.store %185, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 1] : memref<?xf16>
            %130 = affine.load %alloca_1[%arg10, 2] : memref<8x8xf32>
            %186 = arith.truncf %130 : f32 to f16
            affine.store %186, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 2] : memref<?xf16>
            %131 = affine.load %alloca_1[%arg10, 3] : memref<8x8xf32>
            %187 = arith.truncf %131 : f32 to f16
            affine.store %187, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 3] : memref<?xf16>
            %132 = affine.load %alloca_1[%arg10, 4] : memref<8x8xf32>
            %188 = arith.truncf %132 : f32 to f16
            affine.store %188, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 4] : memref<?xf16>
            %133 = affine.load %alloca_1[%arg10, 5] : memref<8x8xf32>
            %189 = arith.truncf %133 : f32 to f16
            affine.store %189, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 5] : memref<?xf16>
            %134 = affine.load %alloca_1[%arg10, 6] : memref<8x8xf32>
            %190 = arith.truncf %134 : f32 to f16
            affine.store %190, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 6] : memref<?xf16>
            %135 = affine.load %alloca_1[%arg10, 7] : memref<8x8xf32>
            %191 = arith.truncf %135 : f32 to f16
            affine.store %191, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%1) + 7] : memref<?xf16>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
