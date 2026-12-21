// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x8_sliced_k_f32x4_bcf_dbuf_offset(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c16_i32 = arith.constant 16 : i32
    %c8_i32 = arith.constant 8 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c32_i32 = arith.constant 32 : i32
    %c31_i32 = arith.constant 31 : i32
    %c64_i32 = arith.constant 64 : i32
    %c7_i32 = arith.constant 7 : i32
    %c4 = arith.constant 4 : index
    %c-1_i32 = arith.constant -1 : i32
    %c3_i32 = arith.constant 3 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c127_i32 = arith.constant 127 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.addi %arg4, %c127_i32 : i32
    %1 = arith.divsi %0, %c128_i32 : i32
    %2 = arith.addi %arg3, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    %6 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %7 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %8 = arith.addi %arg5, %c7_i32 : i32
    %9 = arith.divsi %8, %c8_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %alloca = memref.alloca() : memref<2x8x132xf32>
      %alloca_0 = memref.alloca() : memref<2x8x132xf32>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %12 = arith.index_cast %arg6 : index to i32
      %13 = arith.index_cast %arg7 : index to i32
      %14 = arith.muli %13, %c128_i32 : i32
      %15 = arith.muli %12, %c128_i32 : i32
      %16 = "polygeist.subindex"(%alloca_0, %c0) : (memref<2x8x132xf32>, index) -> memref<8x132xf32>
      %17 = "polygeist.subindex"(%alloca, %c1) : (memref<2x8x132xf32>, index) -> memref<8x132xf32>
      %18 = "polygeist.subindex"(%alloca_0, %c1) : (memref<2x8x132xf32>, index) -> memref<8x132xf32>
      %19 = arith.addi %14, %c64_i32 : i32
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 16) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x8xf32>
        %alloca_2 = memref.alloca() : memref<8xf32>
        %alloca_3 = memref.alloca() : memref<8xf32>
        %alloca_4 = memref.alloca() : memref<4xf32>
        %alloca_5 = memref.alloca() : memref<4xf32>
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
        %25 = arith.andi %23, %c1_i32 : i32
        %26 = arith.shli %25, %c2_i32 : i32
        %27 = arith.index_cast %26 : i32 to index
        %28 = arith.divsi %23, %c32_i32 : i32
        %29 = arith.andi %23, %c31_i32 : i32
        %30 = arith.shli %29, %c2_i32 : i32
        %31 = arith.addi %14, %24 : i32
        %32 = arith.addi %15, %30 : i32
        %33 = arith.muli %31, %arg5 : i32
        %34 = arith.addi %33, %26 : i32
        %35 = arith.muli %28, %arg4 : i32
        %36 = arith.addi %35, %32 : i32
        %37 = "polygeist.memref2pointer"(%alloca_5) : (memref<4xf32>) -> !llvm.ptr
        %38 = arith.index_cast %34 : i32 to index
        %39 = arith.muli %38, %c4 : index
        %40 = arith.index_cast %39 : index to i64
        %41 = llvm.getelementptr %6[%40] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %42 = llvm.load %41 : !llvm.ptr -> f32
        llvm.store %42, %37 : f32, !llvm.ptr
        %43 = llvm.getelementptr %41[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %44 = llvm.load %43 : !llvm.ptr -> f32
        %45 = llvm.getelementptr %37[1] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %44, %45 : f32, !llvm.ptr
        %46 = llvm.getelementptr %41[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %47 = llvm.load %46 : !llvm.ptr -> f32
        %48 = llvm.getelementptr %37[2] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %47, %48 : f32, !llvm.ptr
        %49 = llvm.getelementptr %41[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %50 = llvm.load %49 : !llvm.ptr -> f32
        %51 = llvm.getelementptr %37[3] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %50, %51 : f32, !llvm.ptr
        %52 = "polygeist.memref2pointer"(%alloca_4) : (memref<4xf32>) -> !llvm.ptr
        %53 = arith.index_cast %36 : i32 to index
        %54 = arith.muli %53, %c4 : index
        %55 = arith.index_cast %54 : index to i64
        %56 = llvm.getelementptr %7[%55] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %57 = llvm.load %56 : !llvm.ptr -> f32
        llvm.store %57, %52 : f32, !llvm.ptr
        %58 = llvm.getelementptr %56[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %59 = llvm.load %58 : !llvm.ptr -> f32
        %60 = llvm.getelementptr %52[1] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %59, %60 : f32, !llvm.ptr
        %61 = llvm.getelementptr %56[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %62 = llvm.load %61 : !llvm.ptr -> f32
        %63 = llvm.getelementptr %52[2] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %62, %63 : f32, !llvm.ptr
        %64 = llvm.getelementptr %56[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %65 = llvm.load %64 : !llvm.ptr -> f32
        %66 = llvm.getelementptr %52[3] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %65, %66 : f32, !llvm.ptr
        %67 = arith.index_cast %24 : i32 to index
        %68 = affine.load %alloca_5[0] : memref<4xf32>
        memref.store %68, %alloca[%c0, %27, %67] : memref<2x8x132xf32>
        %69 = affine.load %alloca_5[1] : memref<4xf32>
        %70 = arith.addi %27, %c1 : index
        memref.store %69, %alloca[%c0, %70, %67] : memref<2x8x132xf32>
        %71 = affine.load %alloca_5[2] : memref<4xf32>
        %72 = arith.addi %27, %c2 : index
        memref.store %71, %alloca[%c0, %72, %67] : memref<2x8x132xf32>
        %73 = affine.load %alloca_5[3] : memref<4xf32>
        %74 = arith.addi %27, %c3 : index
        memref.store %73, %alloca[%c0, %74, %67] : memref<2x8x132xf32>
        %75 = arith.index_cast %28 : i32 to index
        %76 = "polygeist.subindex"(%16, %75) : (memref<8x132xf32>, index) -> memref<132xf32>
        %77 = arith.index_cast %30 : i32 to index
        %78 = arith.muli %77, %c4 : index
        %79 = arith.index_cast %78 : index to i64
        %80 = "polygeist.memref2pointer"(%76) : (memref<132xf32>) -> !llvm.ptr
        %81 = llvm.getelementptr %80[%79] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %82 = llvm.load %52 : !llvm.ptr -> f32
        llvm.store %82, %81 : f32, !llvm.ptr
        %83 = llvm.load %60 : !llvm.ptr -> f32
        %84 = llvm.getelementptr %81[1] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %83, %84 : f32, !llvm.ptr
        %85 = llvm.load %63 : !llvm.ptr -> f32
        %86 = llvm.getelementptr %81[2] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %85, %86 : f32, !llvm.ptr
        %87 = llvm.load %66 : !llvm.ptr -> f32
        %88 = llvm.getelementptr %81[3] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %87, %88 : f32, !llvm.ptr
        "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        %89 = "polygeist.memref2pointer"(%alloca_3) : (memref<8xf32>) -> !llvm.ptr
        %90 = arith.muli %21, %c8_i32 : i32
        %91 = arith.divsi %90, %c2_i32 : i32
        %92 = arith.index_cast %91 : i32 to index
        %93 = arith.muli %92, %c4 : index
        %94 = arith.index_cast %93 : index to i64
        %95 = llvm.getelementptr %89[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %96 = arith.addi %91, %c64_i32 : i32
        %97 = arith.index_cast %96 : i32 to index
        %98 = arith.muli %97, %c4 : index
        %99 = arith.index_cast %98 : index to i64
        %100 = "polygeist.memref2pointer"(%alloca_2) : (memref<8xf32>) -> !llvm.ptr
        %101 = arith.muli %20, %c8_i32 : i32
        %102 = arith.divsi %101, %c2_i32 : i32
        %103 = arith.index_cast %102 : i32 to index
        %104 = arith.muli %103, %c4 : index
        %105 = arith.index_cast %104 : index to i64
        %106 = llvm.getelementptr %100[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %107 = arith.addi %102, %c64_i32 : i32
        %108 = arith.index_cast %107 : i32 to index
        %109 = arith.muli %108, %c4 : index
        %110 = arith.index_cast %109 : index to i64
        %111 = arith.addi %26, %c1_i32 : i32
        %112 = arith.index_cast %111 : i32 to index
        %113 = arith.addi %26, %c2_i32 : i32
        %114 = arith.index_cast %113 : i32 to index
        %115 = arith.addi %26, %c3_i32 : i32
        %116 = arith.index_cast %115 : i32 to index
        %117 = llvm.getelementptr %89[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %118 = llvm.getelementptr %89[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %119 = llvm.getelementptr %89[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %120 = llvm.getelementptr %95[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %121 = llvm.getelementptr %95[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %122 = llvm.getelementptr %95[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %123 = llvm.getelementptr %100[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %124 = llvm.getelementptr %100[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %125 = llvm.getelementptr %100[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %126 = llvm.getelementptr %106[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %127 = llvm.getelementptr %106[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %128 = llvm.getelementptr %106[3] : (!llvm.ptr) -> !llvm.ptr, f32
        affine.for %arg10 = 1 to %10 {
          %132 = arith.index_cast %arg10 : index to i32
          %133 = arith.addi %132, %c-1_i32 : i32
          %134 = arith.andi %133, %c1_i32 : i32
          %135 = arith.andi %132, %c1_i32 : i32
          %136 = arith.muli %132, %c8_i32 : i32
          %137 = arith.addi %136, %26 : i32
          %138 = arith.addi %33, %137 : i32
          %139 = arith.addi %136, %28 : i32
          %140 = arith.muli %139, %arg4 : i32
          %141 = arith.addi %140, %32 : i32
          %142 = arith.index_cast %138 : i32 to index
          %143 = arith.muli %142, %c4 : index
          %144 = arith.index_cast %143 : index to i64
          %145 = llvm.getelementptr %6[%144] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %146 = llvm.load %145 : !llvm.ptr -> f32
          llvm.store %146, %37 : f32, !llvm.ptr
          %147 = llvm.getelementptr %145[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %148 = llvm.load %147 : !llvm.ptr -> f32
          llvm.store %148, %45 : f32, !llvm.ptr
          %149 = llvm.getelementptr %145[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %150 = llvm.load %149 : !llvm.ptr -> f32
          llvm.store %150, %48 : f32, !llvm.ptr
          %151 = llvm.getelementptr %145[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %152 = llvm.load %151 : !llvm.ptr -> f32
          llvm.store %152, %51 : f32, !llvm.ptr
          %153 = arith.index_cast %141 : i32 to index
          %154 = arith.muli %153, %c4 : index
          %155 = arith.index_cast %154 : index to i64
          %156 = llvm.getelementptr %7[%155] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %157 = llvm.load %156 : !llvm.ptr -> f32
          llvm.store %157, %52 : f32, !llvm.ptr
          %158 = llvm.getelementptr %156[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %159 = llvm.load %158 : !llvm.ptr -> f32
          llvm.store %159, %60 : f32, !llvm.ptr
          %160 = llvm.getelementptr %156[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %161 = llvm.load %160 : !llvm.ptr -> f32
          llvm.store %161, %63 : f32, !llvm.ptr
          %162 = llvm.getelementptr %156[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %163 = llvm.load %162 : !llvm.ptr -> f32
          llvm.store %163, %66 : f32, !llvm.ptr
          %164 = arith.index_cast %134 : i32 to index
          %165 = "polygeist.subindex"(%alloca, %164) : (memref<2x8x132xf32>, index) -> memref<8x132xf32>
          %166 = "polygeist.subindex"(%alloca_0, %164) : (memref<2x8x132xf32>, index) -> memref<8x132xf32>
          affine.for %arg11 = 0 to 8 {
            %183 = "polygeist.subindex"(%165, %arg11) : (memref<8x132xf32>, index) -> memref<132xf32>
            %184 = "polygeist.memref2pointer"(%183) : (memref<132xf32>) -> !llvm.ptr
            %185 = llvm.getelementptr %184[%94] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %186 = llvm.load %185 : !llvm.ptr -> f32
            llvm.store %186, %89 : f32, !llvm.ptr
            %187 = llvm.getelementptr %185[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %188 = llvm.load %187 : !llvm.ptr -> f32
            llvm.store %188, %117 : f32, !llvm.ptr
            %189 = llvm.getelementptr %185[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %190 = llvm.load %189 : !llvm.ptr -> f32
            llvm.store %190, %118 : f32, !llvm.ptr
            %191 = llvm.getelementptr %185[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %192 = llvm.load %191 : !llvm.ptr -> f32
            llvm.store %192, %119 : f32, !llvm.ptr
            %193 = llvm.getelementptr %184[%99] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %194 = llvm.load %193 : !llvm.ptr -> f32
            llvm.store %194, %95 : f32, !llvm.ptr
            %195 = llvm.getelementptr %193[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %196 = llvm.load %195 : !llvm.ptr -> f32
            llvm.store %196, %120 : f32, !llvm.ptr
            %197 = llvm.getelementptr %193[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %198 = llvm.load %197 : !llvm.ptr -> f32
            llvm.store %198, %121 : f32, !llvm.ptr
            %199 = llvm.getelementptr %193[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %200 = llvm.load %199 : !llvm.ptr -> f32
            llvm.store %200, %122 : f32, !llvm.ptr
            %201 = "polygeist.subindex"(%166, %arg11) : (memref<8x132xf32>, index) -> memref<132xf32>
            %202 = "polygeist.memref2pointer"(%201) : (memref<132xf32>) -> !llvm.ptr
            %203 = llvm.getelementptr %202[%105] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %204 = llvm.load %203 : !llvm.ptr -> f32
            llvm.store %204, %100 : f32, !llvm.ptr
            %205 = llvm.getelementptr %203[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %206 = llvm.load %205 : !llvm.ptr -> f32
            llvm.store %206, %123 : f32, !llvm.ptr
            %207 = llvm.getelementptr %203[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %208 = llvm.load %207 : !llvm.ptr -> f32
            llvm.store %208, %124 : f32, !llvm.ptr
            %209 = llvm.getelementptr %203[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %210 = llvm.load %209 : !llvm.ptr -> f32
            llvm.store %210, %125 : f32, !llvm.ptr
            %211 = llvm.getelementptr %202[%110] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %212 = llvm.load %211 : !llvm.ptr -> f32
            llvm.store %212, %106 : f32, !llvm.ptr
            %213 = llvm.getelementptr %211[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %214 = llvm.load %213 : !llvm.ptr -> f32
            llvm.store %214, %126 : f32, !llvm.ptr
            %215 = llvm.getelementptr %211[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %216 = llvm.load %215 : !llvm.ptr -> f32
            llvm.store %216, %127 : f32, !llvm.ptr
            %217 = llvm.getelementptr %211[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %218 = llvm.load %217 : !llvm.ptr -> f32
            llvm.store %218, %128 : f32, !llvm.ptr
            affine.for %arg12 = 0 to 8 {
              affine.for %arg13 = 0 to 8 {
                %219 = affine.load %alloca_3[%arg12] : memref<8xf32>
                %220 = affine.load %alloca_2[%arg13] : memref<8xf32>
                %221 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                %222 = func.call @__nv_fmaf_rn(%219, %220, %221) : (f32, f32, f32) -> f32
                affine.store %222, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
              }
            }
          }
          %167 = arith.index_cast %135 : i32 to index
          %168 = affine.load %alloca_5[0] : memref<4xf32>
          memref.store %168, %alloca[%167, %27, %67] : memref<2x8x132xf32>
          %169 = affine.load %alloca_5[1] : memref<4xf32>
          memref.store %169, %alloca[%167, %112, %67] : memref<2x8x132xf32>
          %170 = affine.load %alloca_5[2] : memref<4xf32>
          memref.store %170, %alloca[%167, %114, %67] : memref<2x8x132xf32>
          %171 = affine.load %alloca_5[3] : memref<4xf32>
          memref.store %171, %alloca[%167, %116, %67] : memref<2x8x132xf32>
          %172 = "polygeist.subindex"(%alloca_0, %167) : (memref<2x8x132xf32>, index) -> memref<8x132xf32>
          %173 = "polygeist.subindex"(%172, %75) : (memref<8x132xf32>, index) -> memref<132xf32>
          %174 = "polygeist.memref2pointer"(%173) : (memref<132xf32>) -> !llvm.ptr
          %175 = llvm.getelementptr %174[%79] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %176 = llvm.load %52 : !llvm.ptr -> f32
          llvm.store %176, %175 : f32, !llvm.ptr
          %177 = llvm.load %60 : !llvm.ptr -> f32
          %178 = llvm.getelementptr %175[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %177, %178 : f32, !llvm.ptr
          %179 = llvm.load %63 : !llvm.ptr -> f32
          %180 = llvm.getelementptr %175[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %179, %180 : f32, !llvm.ptr
          %181 = llvm.load %66 : !llvm.ptr -> f32
          %182 = llvm.getelementptr %175[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %181, %182 : f32, !llvm.ptr
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        }
        affine.for %arg10 = 0 to 8 {
          %132 = "polygeist.subindex"(%17, %arg10) : (memref<8x132xf32>, index) -> memref<132xf32>
          %133 = "polygeist.memref2pointer"(%132) : (memref<132xf32>) -> !llvm.ptr
          %134 = llvm.getelementptr %133[%94] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %135 = llvm.load %134 : !llvm.ptr -> f32
          llvm.store %135, %89 : f32, !llvm.ptr
          %136 = llvm.getelementptr %134[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %137 = llvm.load %136 : !llvm.ptr -> f32
          llvm.store %137, %117 : f32, !llvm.ptr
          %138 = llvm.getelementptr %134[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %139 = llvm.load %138 : !llvm.ptr -> f32
          llvm.store %139, %118 : f32, !llvm.ptr
          %140 = llvm.getelementptr %134[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %141 = llvm.load %140 : !llvm.ptr -> f32
          llvm.store %141, %119 : f32, !llvm.ptr
          %142 = llvm.getelementptr %133[%99] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %143 = llvm.load %142 : !llvm.ptr -> f32
          llvm.store %143, %95 : f32, !llvm.ptr
          %144 = llvm.getelementptr %142[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %145 = llvm.load %144 : !llvm.ptr -> f32
          llvm.store %145, %120 : f32, !llvm.ptr
          %146 = llvm.getelementptr %142[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %147 = llvm.load %146 : !llvm.ptr -> f32
          llvm.store %147, %121 : f32, !llvm.ptr
          %148 = llvm.getelementptr %142[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %149 = llvm.load %148 : !llvm.ptr -> f32
          llvm.store %149, %122 : f32, !llvm.ptr
          %150 = "polygeist.subindex"(%18, %arg10) : (memref<8x132xf32>, index) -> memref<132xf32>
          %151 = "polygeist.memref2pointer"(%150) : (memref<132xf32>) -> !llvm.ptr
          %152 = llvm.getelementptr %151[%105] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %153 = llvm.load %152 : !llvm.ptr -> f32
          llvm.store %153, %100 : f32, !llvm.ptr
          %154 = llvm.getelementptr %152[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %155 = llvm.load %154 : !llvm.ptr -> f32
          llvm.store %155, %123 : f32, !llvm.ptr
          %156 = llvm.getelementptr %152[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %157 = llvm.load %156 : !llvm.ptr -> f32
          llvm.store %157, %124 : f32, !llvm.ptr
          %158 = llvm.getelementptr %152[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %159 = llvm.load %158 : !llvm.ptr -> f32
          llvm.store %159, %125 : f32, !llvm.ptr
          %160 = llvm.getelementptr %151[%110] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %161 = llvm.load %160 : !llvm.ptr -> f32
          llvm.store %161, %106 : f32, !llvm.ptr
          %162 = llvm.getelementptr %160[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %163 = llvm.load %162 : !llvm.ptr -> f32
          llvm.store %163, %126 : f32, !llvm.ptr
          %164 = llvm.getelementptr %160[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %165 = llvm.load %164 : !llvm.ptr -> f32
          llvm.store %165, %127 : f32, !llvm.ptr
          %166 = llvm.getelementptr %160[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %167 = llvm.load %166 : !llvm.ptr -> f32
          llvm.store %167, %128 : f32, !llvm.ptr
          affine.for %arg11 = 0 to 8 {
            affine.for %arg12 = 0 to 8 {
              %168 = affine.load %alloca_3[%arg11] : memref<8xf32>
              %169 = affine.load %alloca_2[%arg12] : memref<8xf32>
              %170 = affine.load %alloca_1[%arg11, %arg12] : memref<8x8xf32>
              %171 = func.call @__nv_fmaf_rn(%168, %169, %170) : (f32, f32, f32) -> f32
              affine.store %171, %alloca_1[%arg11, %arg12] : memref<8x8xf32>
            }
          }
        }
        %129 = arith.addi %14, %91 : i32
        %130 = arith.addi %15, %102 : i32
        affine.for %arg10 = 0 to 4 {
          %132 = arith.index_cast %arg10 : index to i32
          %133 = arith.addi %129, %132 : i32
          %134 = arith.muli %133, %arg4 : i32
          %135 = arith.addi %134, %130 : i32
          %136 = arith.index_cast %135 : i32 to index
          %137 = arith.muli %136, %c4 : index
          %138 = arith.index_cast %137 : index to i64
          %139 = llvm.getelementptr %11[%138] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %140 = "polygeist.subindex"(%alloca_1, %arg10) : (memref<8x8xf32>, index) -> memref<8xf32>
          %141 = "polygeist.memref2pointer"(%140) : (memref<8xf32>) -> !llvm.ptr
          %142 = llvm.load %141 : !llvm.ptr -> f32
          llvm.store %142, %139 : f32, !llvm.ptr
          %143 = llvm.getelementptr %141[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %144 = llvm.load %143 : !llvm.ptr -> f32
          %145 = llvm.getelementptr %139[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %144, %145 : f32, !llvm.ptr
          %146 = llvm.getelementptr %141[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %147 = llvm.load %146 : !llvm.ptr -> f32
          %148 = llvm.getelementptr %139[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %147, %148 : f32, !llvm.ptr
          %149 = llvm.getelementptr %141[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %150 = llvm.load %149 : !llvm.ptr -> f32
          %151 = llvm.getelementptr %139[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %150, %151 : f32, !llvm.ptr
          %152 = arith.addi %135, %c64_i32 : i32
          %153 = arith.index_cast %152 : i32 to index
          %154 = arith.muli %153, %c4 : index
          %155 = arith.index_cast %154 : index to i64
          %156 = llvm.getelementptr %11[%155] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %157 = llvm.getelementptr %141[16] : (!llvm.ptr) -> !llvm.ptr, i8
          %158 = llvm.load %157 : !llvm.ptr -> f32
          llvm.store %158, %156 : f32, !llvm.ptr
          %159 = llvm.getelementptr %157[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %160 = llvm.load %159 : !llvm.ptr -> f32
          %161 = llvm.getelementptr %156[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %160, %161 : f32, !llvm.ptr
          %162 = llvm.getelementptr %157[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %163 = llvm.load %162 : !llvm.ptr -> f32
          %164 = llvm.getelementptr %156[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %163, %164 : f32, !llvm.ptr
          %165 = llvm.getelementptr %157[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %166 = llvm.load %165 : !llvm.ptr -> f32
          %167 = llvm.getelementptr %156[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %166, %167 : f32, !llvm.ptr
        }
        %131 = arith.addi %19, %91 : i32
        affine.for %arg10 = 0 to 4 {
          %132 = arith.index_cast %arg10 : index to i32
          %133 = arith.addi %131, %132 : i32
          %134 = arith.muli %133, %arg4 : i32
          %135 = arith.addi %134, %130 : i32
          %136 = arith.index_cast %135 : i32 to index
          %137 = arith.muli %136, %c4 : index
          %138 = arith.index_cast %137 : index to i64
          %139 = llvm.getelementptr %11[%138] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %140 = arith.addi %132, %c4_i32 : i32
          %141 = arith.index_cast %140 : i32 to index
          %142 = "polygeist.subindex"(%alloca_1, %141) : (memref<8x8xf32>, index) -> memref<8xf32>
          %143 = "polygeist.memref2pointer"(%142) : (memref<8xf32>) -> !llvm.ptr
          %144 = llvm.load %143 : !llvm.ptr -> f32
          llvm.store %144, %139 : f32, !llvm.ptr
          %145 = llvm.getelementptr %143[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %146 = llvm.load %145 : !llvm.ptr -> f32
          %147 = llvm.getelementptr %139[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %146, %147 : f32, !llvm.ptr
          %148 = llvm.getelementptr %143[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %149 = llvm.load %148 : !llvm.ptr -> f32
          %150 = llvm.getelementptr %139[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %149, %150 : f32, !llvm.ptr
          %151 = llvm.getelementptr %143[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %152 = llvm.load %151 : !llvm.ptr -> f32
          %153 = llvm.getelementptr %139[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %152, %153 : f32, !llvm.ptr
          %154 = arith.addi %135, %c64_i32 : i32
          %155 = arith.index_cast %154 : i32 to index
          %156 = arith.muli %155, %c4 : index
          %157 = arith.index_cast %156 : index to i64
          %158 = llvm.getelementptr %11[%157] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %159 = llvm.getelementptr %143[16] : (!llvm.ptr) -> !llvm.ptr, i8
          %160 = llvm.load %159 : !llvm.ptr -> f32
          llvm.store %160, %158 : f32, !llvm.ptr
          %161 = llvm.getelementptr %159[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %162 = llvm.load %161 : !llvm.ptr -> f32
          %163 = llvm.getelementptr %158[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %162, %163 : f32, !llvm.ptr
          %164 = llvm.getelementptr %159[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %165 = llvm.load %164 : !llvm.ptr -> f32
          %166 = llvm.getelementptr %158[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %165, %166 : f32, !llvm.ptr
          %167 = llvm.getelementptr %159[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %168 = llvm.load %167 : !llvm.ptr -> f32
          %169 = llvm.getelementptr %158[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %168, %169 : f32, !llvm.ptr
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf_rn(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
