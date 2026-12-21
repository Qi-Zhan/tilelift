// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
#set = affine_set<(d0, d1, d2)[s0] : (d0 * 128 + d2 * 8 - s0 + d1 floordiv 2 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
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
    %c4 = arith.constant 4 : index
    %c8_i32 = arith.constant 8 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c32_i32 = arith.constant 32 : i32
    %c31_i32 = arith.constant 31 : i32
    %c64_i32 = arith.constant 64 : i32
    %c4_i32 = arith.constant 4 : i32
    %true = arith.constant true
    %c16_i32 = arith.constant 16 : i32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.addi %arg4, %c127_i32 : i32
    %2 = arith.divsi %1, %c128_i32 : i32
    %3 = arith.addi %arg3, %c127_i32 : i32
    %4 = arith.divsi %3, %c128_i32 : i32
    %5 = arith.index_cast %2 : i32 to index
    %6 = arith.index_cast %4 : i32 to index
    %7 = arith.index_cast %arg5 : i32 to index
    %8 = arith.subi %c-8, %7 : index
    %9 = arith.addi %7, %c7 : index
    %10 = arith.cmpi slt, %9, %c0 : index
    %11 = arith.select %10, %8, %9 : index
    %12 = arith.divsi %11, %c8 : index
    %13 = arith.subi %c-1, %12 : index
    %14 = arith.select %10, %13, %12 : index
    %15 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %16 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %17 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%5), symbol(%6)) {
      %alloca = memref.alloca() : memref<8x132xf32>
      %alloca_0 = memref.alloca() : memref<8x132xf32>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %18 = arith.index_cast %arg6 : index to i32
      %19 = arith.index_cast %arg7 : index to i32
      %20 = arith.muli %19, %c128_i32 : i32
      %21 = arith.muli %18, %c128_i32 : i32
      %22 = arith.addi %20, %c64_i32 : i32
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 16) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x8xf32>
        %alloca_2 = memref.alloca() : memref<8xf32>
        %alloca_3 = memref.alloca() : memref<8xf32>
        %alloca_4 = memref.alloca() : memref<4xf32>
        %alloca_5 = memref.alloca() : memref<4xf32>
        %23 = arith.index_cast %arg8 : index to i32
        %24 = arith.index_cast %arg9 : index to i32
        %25 = arith.muli %24, %c16_i32 : i32
        %26 = arith.addi %25, %23 : i32
        affine.for %arg10 = 0 to 8 {
          affine.for %arg11 = 0 to 8 {
            affine.store %cst, %alloca_1[%arg10, %arg11] : memref<8x8xf32>
          }
        }
        %27 = arith.divsi %26, %c2_i32 : i32
        %28 = arith.index_cast %27 : i32 to index
        %29 = arith.andi %26, %c1_i32 : i32
        %30 = arith.shli %29, %c2_i32 : i32
        %31 = arith.index_cast %30 : i32 to index
        %32 = arith.divsi %26, %c32_i32 : i32
        %33 = arith.andi %26, %c31_i32 : i32
        %34 = arith.shli %33, %c2_i32 : i32
        %35 = arith.addi %20, %27 : i32
        %36 = arith.addi %21, %34 : i32
        %37 = affine.if #set(%arg7, %arg8, %arg9)[%0] -> i1 {
          affine.yield %true : i1
        } else {
          %39 = arith.cmpi sge, %36, %arg4 : i32
          affine.yield %39 : i1
        }
        %38 = arith.xori %37, %true : i1
        scf.if %38 {
          %39 = arith.muli %35, %arg5 : i32
          %40 = "polygeist.memref2pointer"(%alloca_5) : (memref<4xf32>) -> !llvm.ptr
          %41 = "polygeist.memref2pointer"(%alloca_4) : (memref<4xf32>) -> !llvm.ptr
          %42 = arith.index_cast %32 : i32 to index
          %43 = "polygeist.subindex"(%alloca_0, %42) : (memref<8x132xf32>, index) -> memref<132xf32>
          %44 = arith.index_cast %34 : i32 to index
          %45 = arith.muli %44, %c4 : index
          %46 = arith.index_cast %45 : index to i64
          %47 = "polygeist.memref2pointer"(%43) : (memref<132xf32>) -> !llvm.ptr
          %48 = llvm.getelementptr %47[%46] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %49 = "polygeist.memref2pointer"(%alloca_3) : (memref<8xf32>) -> !llvm.ptr
          %50 = arith.muli %24, %c8_i32 : i32
          %51 = arith.divsi %50, %c2_i32 : i32
          %52 = arith.index_cast %51 : i32 to index
          %53 = arith.muli %52, %c4 : index
          %54 = arith.index_cast %53 : index to i64
          %55 = llvm.getelementptr %49[16] : (!llvm.ptr) -> !llvm.ptr, i8
          %56 = arith.addi %51, %c64_i32 : i32
          %57 = arith.index_cast %56 : i32 to index
          %58 = arith.muli %57, %c4 : index
          %59 = arith.index_cast %58 : index to i64
          %60 = "polygeist.memref2pointer"(%alloca_2) : (memref<8xf32>) -> !llvm.ptr
          %61 = arith.muli %23, %c8_i32 : i32
          %62 = arith.divsi %61, %c2_i32 : i32
          %63 = arith.index_cast %62 : i32 to index
          %64 = arith.muli %63, %c4 : index
          %65 = arith.index_cast %64 : index to i64
          %66 = llvm.getelementptr %60[16] : (!llvm.ptr) -> !llvm.ptr, i8
          %67 = arith.addi %62, %c64_i32 : i32
          %68 = arith.index_cast %67 : i32 to index
          %69 = arith.muli %68, %c4 : index
          %70 = arith.index_cast %69 : index to i64
          %71 = llvm.getelementptr %40[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %72 = llvm.getelementptr %40[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %73 = llvm.getelementptr %40[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %74 = llvm.getelementptr %41[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %75 = llvm.getelementptr %41[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %76 = llvm.getelementptr %41[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %77 = llvm.getelementptr %48[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %78 = llvm.getelementptr %48[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %79 = llvm.getelementptr %48[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %80 = llvm.getelementptr %49[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %81 = llvm.getelementptr %49[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %82 = llvm.getelementptr %49[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %83 = llvm.getelementptr %55[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %84 = llvm.getelementptr %55[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %85 = llvm.getelementptr %55[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %86 = llvm.getelementptr %60[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %87 = llvm.getelementptr %60[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %88 = llvm.getelementptr %60[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %89 = llvm.getelementptr %66[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %90 = llvm.getelementptr %66[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %91 = llvm.getelementptr %66[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %92 = arith.addi %31, %c1 : index
          %93 = arith.addi %31, %c2 : index
          %94 = arith.addi %31, %c3 : index
          affine.for %arg10 = 0 to %14 {
            %98 = arith.index_cast %arg10 : index to i32
            %99 = arith.muli %98, %c8_i32 : i32
            %100 = arith.addi %99, %30 : i32
            %101 = arith.addi %39, %100 : i32
            %102 = arith.addi %99, %32 : i32
            %103 = arith.muli %102, %arg4 : i32
            %104 = arith.addi %103, %36 : i32
            %105 = arith.index_cast %101 : i32 to index
            %106 = arith.muli %105, %c4 : index
            %107 = arith.index_cast %106 : index to i64
            %108 = llvm.getelementptr %15[%107] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %109 = llvm.load %108 : !llvm.ptr -> f32
            llvm.store %109, %40 : f32, !llvm.ptr
            %110 = llvm.getelementptr %108[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %111 = llvm.load %110 : !llvm.ptr -> f32
            llvm.store %111, %71 : f32, !llvm.ptr
            %112 = llvm.getelementptr %108[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %113 = llvm.load %112 : !llvm.ptr -> f32
            llvm.store %113, %72 : f32, !llvm.ptr
            %114 = llvm.getelementptr %108[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %115 = llvm.load %114 : !llvm.ptr -> f32
            llvm.store %115, %73 : f32, !llvm.ptr
            %116 = arith.index_cast %104 : i32 to index
            %117 = arith.muli %116, %c4 : index
            %118 = arith.index_cast %117 : index to i64
            %119 = llvm.getelementptr %16[%118] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %120 = llvm.load %119 : !llvm.ptr -> f32
            llvm.store %120, %41 : f32, !llvm.ptr
            %121 = llvm.getelementptr %119[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %122 = llvm.load %121 : !llvm.ptr -> f32
            llvm.store %122, %74 : f32, !llvm.ptr
            %123 = llvm.getelementptr %119[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %124 = llvm.load %123 : !llvm.ptr -> f32
            llvm.store %124, %75 : f32, !llvm.ptr
            %125 = llvm.getelementptr %119[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %126 = llvm.load %125 : !llvm.ptr -> f32
            llvm.store %126, %76 : f32, !llvm.ptr
            %127 = affine.load %alloca_5[0] : memref<4xf32>
            memref.store %127, %alloca[%31, %28] : memref<8x132xf32>
            %128 = affine.load %alloca_5[1] : memref<4xf32>
            memref.store %128, %alloca[%92, %28] : memref<8x132xf32>
            %129 = affine.load %alloca_5[2] : memref<4xf32>
            memref.store %129, %alloca[%93, %28] : memref<8x132xf32>
            %130 = affine.load %alloca_5[3] : memref<4xf32>
            memref.store %130, %alloca[%94, %28] : memref<8x132xf32>
            %131 = llvm.load %41 : !llvm.ptr -> f32
            llvm.store %131, %48 : f32, !llvm.ptr
            %132 = llvm.load %74 : !llvm.ptr -> f32
            llvm.store %132, %77 : f32, !llvm.ptr
            %133 = llvm.load %75 : !llvm.ptr -> f32
            llvm.store %133, %78 : f32, !llvm.ptr
            %134 = llvm.load %76 : !llvm.ptr -> f32
            llvm.store %134, %79 : f32, !llvm.ptr
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
            affine.for %arg11 = 0 to 8 {
              %135 = "polygeist.subindex"(%alloca, %arg11) : (memref<8x132xf32>, index) -> memref<132xf32>
              %136 = "polygeist.memref2pointer"(%135) : (memref<132xf32>) -> !llvm.ptr
              %137 = llvm.getelementptr %136[%54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %138 = llvm.load %137 : !llvm.ptr -> f32
              llvm.store %138, %49 : f32, !llvm.ptr
              %139 = llvm.getelementptr %137[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %140 = llvm.load %139 : !llvm.ptr -> f32
              llvm.store %140, %80 : f32, !llvm.ptr
              %141 = llvm.getelementptr %137[2] : (!llvm.ptr) -> !llvm.ptr, f32
              %142 = llvm.load %141 : !llvm.ptr -> f32
              llvm.store %142, %81 : f32, !llvm.ptr
              %143 = llvm.getelementptr %137[3] : (!llvm.ptr) -> !llvm.ptr, f32
              %144 = llvm.load %143 : !llvm.ptr -> f32
              llvm.store %144, %82 : f32, !llvm.ptr
              %145 = llvm.getelementptr %136[%59] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %146 = llvm.load %145 : !llvm.ptr -> f32
              llvm.store %146, %55 : f32, !llvm.ptr
              %147 = llvm.getelementptr %145[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %148 = llvm.load %147 : !llvm.ptr -> f32
              llvm.store %148, %83 : f32, !llvm.ptr
              %149 = llvm.getelementptr %145[2] : (!llvm.ptr) -> !llvm.ptr, f32
              %150 = llvm.load %149 : !llvm.ptr -> f32
              llvm.store %150, %84 : f32, !llvm.ptr
              %151 = llvm.getelementptr %145[3] : (!llvm.ptr) -> !llvm.ptr, f32
              %152 = llvm.load %151 : !llvm.ptr -> f32
              llvm.store %152, %85 : f32, !llvm.ptr
              %153 = "polygeist.subindex"(%alloca_0, %arg11) : (memref<8x132xf32>, index) -> memref<132xf32>
              %154 = "polygeist.memref2pointer"(%153) : (memref<132xf32>) -> !llvm.ptr
              %155 = llvm.getelementptr %154[%65] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %156 = llvm.load %155 : !llvm.ptr -> f32
              llvm.store %156, %60 : f32, !llvm.ptr
              %157 = llvm.getelementptr %155[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %158 = llvm.load %157 : !llvm.ptr -> f32
              llvm.store %158, %86 : f32, !llvm.ptr
              %159 = llvm.getelementptr %155[2] : (!llvm.ptr) -> !llvm.ptr, f32
              %160 = llvm.load %159 : !llvm.ptr -> f32
              llvm.store %160, %87 : f32, !llvm.ptr
              %161 = llvm.getelementptr %155[3] : (!llvm.ptr) -> !llvm.ptr, f32
              %162 = llvm.load %161 : !llvm.ptr -> f32
              llvm.store %162, %88 : f32, !llvm.ptr
              %163 = llvm.getelementptr %154[%70] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %164 = llvm.load %163 : !llvm.ptr -> f32
              llvm.store %164, %66 : f32, !llvm.ptr
              %165 = llvm.getelementptr %163[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %166 = llvm.load %165 : !llvm.ptr -> f32
              llvm.store %166, %89 : f32, !llvm.ptr
              %167 = llvm.getelementptr %163[2] : (!llvm.ptr) -> !llvm.ptr, f32
              %168 = llvm.load %167 : !llvm.ptr -> f32
              llvm.store %168, %90 : f32, !llvm.ptr
              %169 = llvm.getelementptr %163[3] : (!llvm.ptr) -> !llvm.ptr, f32
              %170 = llvm.load %169 : !llvm.ptr -> f32
              llvm.store %170, %91 : f32, !llvm.ptr
              affine.for %arg12 = 0 to 8 {
                affine.for %arg13 = 0 to 8 {
                  %171 = affine.load %alloca_3[%arg12] : memref<8xf32>
                  %172 = affine.load %alloca_2[%arg13] : memref<8xf32>
                  %173 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                  %174 = func.call @__nv_fmaf_rn(%171, %172, %173) : (f32, f32, f32) -> f32
                  affine.store %174, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                }
              }
            }
            "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          }
          %95 = arith.addi %20, %51 : i32
          %96 = arith.addi %21, %62 : i32
          affine.for %arg10 = 0 to 4 {
            %98 = arith.index_cast %arg10 : index to i32
            %99 = arith.addi %95, %98 : i32
            %100 = arith.muli %99, %arg4 : i32
            %101 = arith.addi %100, %96 : i32
            %102 = arith.index_cast %101 : i32 to index
            %103 = arith.muli %102, %c4 : index
            %104 = arith.index_cast %103 : index to i64
            %105 = llvm.getelementptr %17[%104] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %106 = "polygeist.subindex"(%alloca_1, %arg10) : (memref<8x8xf32>, index) -> memref<8xf32>
            %107 = "polygeist.memref2pointer"(%106) : (memref<8xf32>) -> !llvm.ptr
            %108 = llvm.load %107 : !llvm.ptr -> f32
            llvm.store %108, %105 : f32, !llvm.ptr
            %109 = llvm.getelementptr %107[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %110 = llvm.load %109 : !llvm.ptr -> f32
            %111 = llvm.getelementptr %105[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %110, %111 : f32, !llvm.ptr
            %112 = llvm.getelementptr %107[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %113 = llvm.load %112 : !llvm.ptr -> f32
            %114 = llvm.getelementptr %105[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %113, %114 : f32, !llvm.ptr
            %115 = llvm.getelementptr %107[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %116 = llvm.load %115 : !llvm.ptr -> f32
            %117 = llvm.getelementptr %105[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %116, %117 : f32, !llvm.ptr
            %118 = arith.addi %101, %c64_i32 : i32
            %119 = arith.index_cast %118 : i32 to index
            %120 = arith.muli %119, %c4 : index
            %121 = arith.index_cast %120 : index to i64
            %122 = llvm.getelementptr %17[%121] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %123 = llvm.getelementptr %107[16] : (!llvm.ptr) -> !llvm.ptr, i8
            %124 = llvm.load %123 : !llvm.ptr -> f32
            llvm.store %124, %122 : f32, !llvm.ptr
            %125 = llvm.getelementptr %123[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %126 = llvm.load %125 : !llvm.ptr -> f32
            %127 = llvm.getelementptr %122[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %126, %127 : f32, !llvm.ptr
            %128 = llvm.getelementptr %123[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %129 = llvm.load %128 : !llvm.ptr -> f32
            %130 = llvm.getelementptr %122[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %129, %130 : f32, !llvm.ptr
            %131 = llvm.getelementptr %123[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %132 = llvm.load %131 : !llvm.ptr -> f32
            %133 = llvm.getelementptr %122[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %132, %133 : f32, !llvm.ptr
          }
          %97 = arith.addi %22, %51 : i32
          affine.for %arg10 = 0 to 4 {
            %98 = arith.index_cast %arg10 : index to i32
            %99 = arith.addi %97, %98 : i32
            %100 = arith.muli %99, %arg4 : i32
            %101 = arith.addi %100, %96 : i32
            %102 = arith.index_cast %101 : i32 to index
            %103 = arith.muli %102, %c4 : index
            %104 = arith.index_cast %103 : index to i64
            %105 = llvm.getelementptr %17[%104] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %106 = arith.addi %98, %c4_i32 : i32
            %107 = arith.index_cast %106 : i32 to index
            %108 = "polygeist.subindex"(%alloca_1, %107) : (memref<8x8xf32>, index) -> memref<8xf32>
            %109 = "polygeist.memref2pointer"(%108) : (memref<8xf32>) -> !llvm.ptr
            %110 = llvm.load %109 : !llvm.ptr -> f32
            llvm.store %110, %105 : f32, !llvm.ptr
            %111 = llvm.getelementptr %109[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %112 = llvm.load %111 : !llvm.ptr -> f32
            %113 = llvm.getelementptr %105[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %112, %113 : f32, !llvm.ptr
            %114 = llvm.getelementptr %109[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %115 = llvm.load %114 : !llvm.ptr -> f32
            %116 = llvm.getelementptr %105[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %115, %116 : f32, !llvm.ptr
            %117 = llvm.getelementptr %109[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %118 = llvm.load %117 : !llvm.ptr -> f32
            %119 = llvm.getelementptr %105[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %118, %119 : f32, !llvm.ptr
            %120 = arith.addi %101, %c64_i32 : i32
            %121 = arith.index_cast %120 : i32 to index
            %122 = arith.muli %121, %c4 : index
            %123 = arith.index_cast %122 : index to i64
            %124 = llvm.getelementptr %17[%123] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %125 = llvm.getelementptr %109[16] : (!llvm.ptr) -> !llvm.ptr, i8
            %126 = llvm.load %125 : !llvm.ptr -> f32
            llvm.store %126, %124 : f32, !llvm.ptr
            %127 = llvm.getelementptr %125[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %128 = llvm.load %127 : !llvm.ptr -> f32
            %129 = llvm.getelementptr %124[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %128, %129 : f32, !llvm.ptr
            %130 = llvm.getelementptr %125[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %131 = llvm.load %130 : !llvm.ptr -> f32
            %132 = llvm.getelementptr %124[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %131, %132 : f32, !llvm.ptr
            %133 = llvm.getelementptr %125[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %134 = llvm.load %133 : !llvm.ptr -> f32
            %135 = llvm.getelementptr %124[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %134, %135 : f32, !llvm.ptr
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf_rn(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
