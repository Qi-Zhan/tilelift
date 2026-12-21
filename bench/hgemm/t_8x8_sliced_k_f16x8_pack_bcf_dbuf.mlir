// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
#set = affine_set<(d0, d1, d2)[s0] : (d0 * 128 + d2 * 8 - s0 + d1 floordiv 2 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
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
    %c-1_i32 = arith.constant -1 : i32
    %true = arith.constant true
    %c7_i32 = arith.constant 7 : i32
    %c6_i32 = arith.constant 6 : i32
    %c5_i32 = arith.constant 5 : i32
    %c4_i32 = arith.constant 4 : i32
    %c3_i32 = arith.constant 3 : i32
    %c31_i32 = arith.constant 31 : i32
    %c32_i32 = arith.constant 32 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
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
      %alloca = memref.alloca() : memref<2x8x136xf16>
      %alloca_0 = memref.alloca() : memref<2x8x136xf16>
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
        %22 = arith.muli %21, %c8_i32 : i32
        %23 = arith.muli %21, %c16_i32 : i32
        %24 = arith.addi %23, %20 : i32
        affine.for %arg10 = 0 to 8 {
          affine.for %arg11 = 0 to 8 {
            affine.store %cst, %alloca_1[%arg10, %arg11] : memref<8x8xf32>
          }
        }
        %25 = arith.divsi %24, %c2_i32 : i32
        %26 = arith.index_cast %25 : i32 to index
        %27 = arith.andi %24, %c1_i32 : i32
        %28 = arith.shli %27, %c2_i32 : i32
        %29 = arith.index_cast %28 : i32 to index
        %30 = arith.divsi %24, %c32_i32 : i32
        %31 = arith.index_cast %30 : i32 to index
        %32 = arith.muli %30, %arg4 : i32
        %33 = arith.index_cast %32 : i32 to index
        %34 = arith.andi %24, %c31_i32 : i32
        %35 = arith.shli %34, %c2_i32 : i32
        %36 = arith.index_cast %35 : i32 to index
        %37 = arith.addi %18, %25 : i32
        %38 = arith.muli %37, %arg5 : i32
        %39 = arith.index_cast %38 : i32 to index
        %40 = arith.addi %19, %35 : i32
        %41 = arith.index_cast %40 : i32 to index
        %42 = affine.if #set(%arg7, %arg8, %arg9)[%0] -> i1 {
          affine.yield %true : i1
        } else {
          %44 = arith.cmpi sge, %40, %arg4 : i32
          affine.yield %44 : i1
        }
        %43 = arith.xori %42, %true : i1
        scf.if %43 {
          %44 = arith.addi %39, %29 : index
          %45 = memref.load %arg0[%44] : memref<?xf16>
          %46 = arith.addi %44, %c1 : index
          %47 = memref.load %arg0[%46] : memref<?xf16>
          %48 = arith.addi %44, %c2 : index
          %49 = memref.load %arg0[%48] : memref<?xf16>
          %50 = arith.addi %44, %c3 : index
          %51 = memref.load %arg0[%50] : memref<?xf16>
          %52 = arith.addi %33, %41 : index
          %53 = memref.load %arg1[%52] : memref<?xf16>
          %54 = arith.addi %52, %c1 : index
          %55 = memref.load %arg1[%54] : memref<?xf16>
          %56 = arith.addi %52, %c2 : index
          %57 = memref.load %arg1[%56] : memref<?xf16>
          %58 = arith.addi %52, %c3 : index
          %59 = memref.load %arg1[%58] : memref<?xf16>
          memref.store %45, %alloca[%c0, %29, %26] : memref<2x8x136xf16>
          %60 = arith.addi %29, %c1 : index
          memref.store %47, %alloca[%c0, %60, %26] : memref<2x8x136xf16>
          %61 = arith.addi %29, %c2 : index
          memref.store %49, %alloca[%c0, %61, %26] : memref<2x8x136xf16>
          %62 = arith.addi %29, %c3 : index
          memref.store %51, %alloca[%c0, %62, %26] : memref<2x8x136xf16>
          memref.store %53, %alloca_0[%c0, %31, %36] : memref<2x8x136xf16>
          %63 = arith.addi %36, %c1 : index
          memref.store %55, %alloca_0[%c0, %31, %63] : memref<2x8x136xf16>
          %64 = arith.addi %36, %c2 : index
          memref.store %57, %alloca_0[%c0, %31, %64] : memref<2x8x136xf16>
          %65 = arith.addi %36, %c3 : index
          memref.store %59, %alloca_0[%c0, %31, %65] : memref<2x8x136xf16>
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          %66 = arith.index_cast %22 : i32 to index
          %67 = arith.addi %22, %c1_i32 : i32
          %68 = arith.index_cast %67 : i32 to index
          %69 = arith.addi %22, %c2_i32 : i32
          %70 = arith.index_cast %69 : i32 to index
          %71 = arith.addi %22, %c3_i32 : i32
          %72 = arith.index_cast %71 : i32 to index
          %73 = arith.addi %22, %c4_i32 : i32
          %74 = arith.index_cast %73 : i32 to index
          %75 = arith.addi %22, %c5_i32 : i32
          %76 = arith.index_cast %75 : i32 to index
          %77 = arith.addi %22, %c6_i32 : i32
          %78 = arith.index_cast %77 : i32 to index
          %79 = arith.addi %22, %c7_i32 : i32
          %80 = arith.index_cast %79 : i32 to index
          %81 = arith.muli %20, %c8_i32 : i32
          %82 = arith.index_cast %81 : i32 to index
          %83 = arith.addi %81, %c1_i32 : i32
          %84 = arith.index_cast %83 : i32 to index
          %85 = arith.addi %81, %c2_i32 : i32
          %86 = arith.index_cast %85 : i32 to index
          %87 = arith.addi %81, %c3_i32 : i32
          %88 = arith.index_cast %87 : i32 to index
          %89 = arith.addi %81, %c4_i32 : i32
          %90 = arith.index_cast %89 : i32 to index
          %91 = arith.addi %81, %c5_i32 : i32
          %92 = arith.index_cast %91 : i32 to index
          %93 = arith.addi %81, %c6_i32 : i32
          %94 = arith.index_cast %93 : i32 to index
          %95 = arith.addi %81, %c7_i32 : i32
          %96 = arith.index_cast %95 : i32 to index
          %97 = arith.addi %28, %c1_i32 : i32
          %98 = arith.index_cast %97 : i32 to index
          %99 = arith.addi %28, %c2_i32 : i32
          %100 = arith.index_cast %99 : i32 to index
          %101 = arith.addi %28, %c3_i32 : i32
          %102 = arith.index_cast %101 : i32 to index
          %103 = arith.addi %35, %c1_i32 : i32
          %104 = arith.index_cast %103 : i32 to index
          %105 = arith.addi %35, %c2_i32 : i32
          %106 = arith.index_cast %105 : i32 to index
          %107 = arith.addi %35, %c3_i32 : i32
          %108 = arith.index_cast %107 : i32 to index
          affine.for %arg10 = 1 to %15 {
            %109 = arith.index_cast %arg10 : index to i32
            %110 = arith.addi %109, %c-1_i32 : i32
            %111 = arith.andi %110, %c1_i32 : i32
            %112 = arith.andi %109, %c1_i32 : i32
            %113 = arith.muli %arg10, %c8 : index
            %114 = arith.addi %113, %39 : index
            %115 = arith.addi %114, %29 : index
            %116 = memref.load %arg0[%115] : memref<?xf16>
            %117 = arith.addi %115, %c1 : index
            %118 = memref.load %arg0[%117] : memref<?xf16>
            %119 = arith.addi %115, %c2 : index
            %120 = memref.load %arg0[%119] : memref<?xf16>
            %121 = arith.addi %115, %c3 : index
            %122 = memref.load %arg0[%121] : memref<?xf16>
            %123 = arith.addi %113, %31 : index
            %124 = arith.muli %123, %7 : index
            %125 = arith.addi %124, %41 : index
            %126 = memref.load %arg1[%125] : memref<?xf16>
            %127 = arith.addi %125, %c1 : index
            %128 = memref.load %arg1[%127] : memref<?xf16>
            %129 = arith.addi %125, %c2 : index
            %130 = memref.load %arg1[%129] : memref<?xf16>
            %131 = arith.addi %125, %c3 : index
            %132 = memref.load %arg1[%131] : memref<?xf16>
            %133 = arith.index_cast %111 : i32 to index
            affine.for %arg11 = 0 to 8 {
              %135 = memref.load %alloca[%133, %arg11, %66] : memref<2x8x136xf16>
              affine.store %135, %alloca_3[0] : memref<8xf16>
              %136 = memref.load %alloca[%133, %arg11, %68] : memref<2x8x136xf16>
              affine.store %136, %alloca_3[1] : memref<8xf16>
              %137 = memref.load %alloca[%133, %arg11, %70] : memref<2x8x136xf16>
              affine.store %137, %alloca_3[2] : memref<8xf16>
              %138 = memref.load %alloca[%133, %arg11, %72] : memref<2x8x136xf16>
              affine.store %138, %alloca_3[3] : memref<8xf16>
              %139 = memref.load %alloca[%133, %arg11, %74] : memref<2x8x136xf16>
              affine.store %139, %alloca_3[4] : memref<8xf16>
              %140 = memref.load %alloca[%133, %arg11, %76] : memref<2x8x136xf16>
              affine.store %140, %alloca_3[5] : memref<8xf16>
              %141 = memref.load %alloca[%133, %arg11, %78] : memref<2x8x136xf16>
              affine.store %141, %alloca_3[6] : memref<8xf16>
              %142 = memref.load %alloca[%133, %arg11, %80] : memref<2x8x136xf16>
              affine.store %142, %alloca_3[7] : memref<8xf16>
              %143 = memref.load %alloca_0[%133, %arg11, %82] : memref<2x8x136xf16>
              affine.store %143, %alloca_2[0] : memref<8xf16>
              %144 = memref.load %alloca_0[%133, %arg11, %84] : memref<2x8x136xf16>
              affine.store %144, %alloca_2[1] : memref<8xf16>
              %145 = memref.load %alloca_0[%133, %arg11, %86] : memref<2x8x136xf16>
              affine.store %145, %alloca_2[2] : memref<8xf16>
              %146 = memref.load %alloca_0[%133, %arg11, %88] : memref<2x8x136xf16>
              affine.store %146, %alloca_2[3] : memref<8xf16>
              %147 = memref.load %alloca_0[%133, %arg11, %90] : memref<2x8x136xf16>
              affine.store %147, %alloca_2[4] : memref<8xf16>
              %148 = memref.load %alloca_0[%133, %arg11, %92] : memref<2x8x136xf16>
              affine.store %148, %alloca_2[5] : memref<8xf16>
              %149 = memref.load %alloca_0[%133, %arg11, %94] : memref<2x8x136xf16>
              affine.store %149, %alloca_2[6] : memref<8xf16>
              %150 = memref.load %alloca_0[%133, %arg11, %96] : memref<2x8x136xf16>
              affine.store %150, %alloca_2[7] : memref<8xf16>
              affine.for %arg12 = 0 to 8 {
                affine.for %arg13 = 0 to 8 {
                  %151 = affine.load %alloca_3[%arg12] : memref<8xf16>
                  %152 = affine.load %alloca_2[%arg13] : memref<8xf16>
                  %153 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                  %155 = arith.extf %151 : f16 to f32
                  %156 = arith.extf %152 : f16 to f32
                  %154 = func.call @__nv_fmaf(%155, %156, %153) : (f32, f32, f32) -> f32
                  affine.store %154, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                }
              }
            }
            %134 = arith.index_cast %112 : i32 to index
            memref.store %116, %alloca[%134, %29, %26] : memref<2x8x136xf16>
            memref.store %118, %alloca[%134, %98, %26] : memref<2x8x136xf16>
            memref.store %120, %alloca[%134, %100, %26] : memref<2x8x136xf16>
            memref.store %122, %alloca[%134, %102, %26] : memref<2x8x136xf16>
            memref.store %126, %alloca_0[%134, %31, %36] : memref<2x8x136xf16>
            memref.store %128, %alloca_0[%134, %31, %104] : memref<2x8x136xf16>
            memref.store %130, %alloca_0[%134, %31, %106] : memref<2x8x136xf16>
            memref.store %132, %alloca_0[%134, %31, %108] : memref<2x8x136xf16>
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          }
          affine.for %arg10 = 0 to 8 {
            %109 = affine.load %alloca[1, %arg10, %arg9 * 8] : memref<2x8x136xf16>
            affine.store %109, %alloca_3[0] : memref<8xf16>
            %110 = affine.load %alloca[1, %arg10, %arg9 * 8 + 1] : memref<2x8x136xf16>
            affine.store %110, %alloca_3[1] : memref<8xf16>
            %111 = affine.load %alloca[1, %arg10, %arg9 * 8 + 2] : memref<2x8x136xf16>
            affine.store %111, %alloca_3[2] : memref<8xf16>
            %112 = affine.load %alloca[1, %arg10, %arg9 * 8 + 3] : memref<2x8x136xf16>
            affine.store %112, %alloca_3[3] : memref<8xf16>
            %113 = affine.load %alloca[1, %arg10, %arg9 * 8 + 4] : memref<2x8x136xf16>
            affine.store %113, %alloca_3[4] : memref<8xf16>
            %114 = affine.load %alloca[1, %arg10, %arg9 * 8 + 5] : memref<2x8x136xf16>
            affine.store %114, %alloca_3[5] : memref<8xf16>
            %115 = affine.load %alloca[1, %arg10, %arg9 * 8 + 6] : memref<2x8x136xf16>
            affine.store %115, %alloca_3[6] : memref<8xf16>
            %116 = affine.load %alloca[1, %arg10, %arg9 * 8 + 7] : memref<2x8x136xf16>
            affine.store %116, %alloca_3[7] : memref<8xf16>
            %117 = affine.load %alloca_0[1, %arg10, %arg8 * 8] : memref<2x8x136xf16>
            affine.store %117, %alloca_2[0] : memref<8xf16>
            %118 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 1] : memref<2x8x136xf16>
            affine.store %118, %alloca_2[1] : memref<8xf16>
            %119 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 2] : memref<2x8x136xf16>
            affine.store %119, %alloca_2[2] : memref<8xf16>
            %120 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 3] : memref<2x8x136xf16>
            affine.store %120, %alloca_2[3] : memref<8xf16>
            %121 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 4] : memref<2x8x136xf16>
            affine.store %121, %alloca_2[4] : memref<8xf16>
            %122 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 5] : memref<2x8x136xf16>
            affine.store %122, %alloca_2[5] : memref<8xf16>
            %123 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 6] : memref<2x8x136xf16>
            affine.store %123, %alloca_2[6] : memref<8xf16>
            %124 = affine.load %alloca_0[1, %arg10, %arg8 * 8 + 7] : memref<2x8x136xf16>
            affine.store %124, %alloca_2[7] : memref<8xf16>
            affine.for %arg11 = 0 to 8 {
              affine.for %arg12 = 0 to 8 {
                %125 = affine.load %alloca_3[%arg11] : memref<8xf16>
                %126 = affine.load %alloca_2[%arg12] : memref<8xf16>
                %127 = affine.load %alloca_1[%arg11, %arg12] : memref<8x8xf32>
                %157 = arith.extf %125 : f16 to f32
                %158 = arith.extf %126 : f16 to f32
                %128 = func.call @__nv_fmaf(%157, %158, %127) : (f32, f32, f32) -> f32
                affine.store %128, %alloca_1[%arg11, %arg12] : memref<8x8xf32>
              }
            }
          }
          affine.for %arg10 = 0 to 8 {
            %109 = affine.load %alloca_1[%arg10, 0] : memref<8x8xf32>
            %159 = arith.truncf %109 : f32 to f16
            affine.store %159, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7)] : memref<?xf16>
            %110 = affine.load %alloca_1[%arg10, 1] : memref<8x8xf32>
            %160 = arith.truncf %110 : f32 to f16
            affine.store %160, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 1] : memref<?xf16>
            %111 = affine.load %alloca_1[%arg10, 2] : memref<8x8xf32>
            %161 = arith.truncf %111 : f32 to f16
            affine.store %161, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 2] : memref<?xf16>
            %112 = affine.load %alloca_1[%arg10, 3] : memref<8x8xf32>
            %162 = arith.truncf %112 : f32 to f16
            affine.store %162, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 3] : memref<?xf16>
            %113 = affine.load %alloca_1[%arg10, 4] : memref<8x8xf32>
            %163 = arith.truncf %113 : f32 to f16
            affine.store %163, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 4] : memref<?xf16>
            %114 = affine.load %alloca_1[%arg10, 5] : memref<8x8xf32>
            %164 = arith.truncf %114 : f32 to f16
            affine.store %164, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 5] : memref<?xf16>
            %115 = affine.load %alloca_1[%arg10, 6] : memref<8x8xf32>
            %165 = arith.truncf %115 : f32 to f16
            affine.store %165, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 6] : memref<?xf16>
            %116 = affine.load %alloca_1[%arg10, 7] : memref<8x8xf32>
            %166 = arith.truncf %116 : f32 to f16
            affine.store %166, %arg2[%arg6 * 128 + %arg8 * 8 + (%arg10 + %arg7 * 128 + %arg9 * 8) * symbol(%7) + 7] : memref<?xf16>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
