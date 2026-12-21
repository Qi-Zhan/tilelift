// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x8_sliced_k_f32x4(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c16_i32 = arith.constant 16 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %c32_i32 = arith.constant 32 : i32
    %c8_i32 = arith.constant 8 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c4 = arith.constant 4 : index
    %c7_i32 = arith.constant 7 : i32
    %c0 = arith.constant 0 : index
    %c127_i32 = arith.constant 127 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.addi %arg4, %c127_i32 : i32
    %1 = arith.divsi %0, %c128_i32 : i32
    %2 = arith.addi %arg3, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    %6 = arith.addi %arg5, %c7_i32 : i32
    %7 = arith.divsi %6, %c8_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %10 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %11 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %alloca = memref.alloca() : memref<128x8xf32>
      %alloca_0 = memref.alloca() : memref<8x128xf32>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %12 = arith.index_cast %arg6 : index to i32
      %13 = arith.index_cast %arg7 : index to i32
      %14 = arith.muli %13, %c128_i32 : i32
      %15 = arith.muli %12, %c128_i32 : i32
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 16) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x8xf32>
        %16 = arith.index_cast %arg8 : index to i32
        %17 = arith.index_cast %arg9 : index to i32
        %18 = arith.muli %17, %c16_i32 : i32
        %19 = arith.addi %18, %16 : i32
        %20 = arith.divsi %19, %c2_i32 : i32
        %21 = arith.remsi %19, %c2_i32 : i32
        %22 = arith.cmpi eq, %21, %c0_i32 : i32
        %23 = arith.select %22, %c0_i32, %c4_i32 : i32
        %24 = arith.divsi %19, %c32_i32 : i32
        %25 = arith.remsi %19, %c32_i32 : i32
        %26 = arith.muli %25, %c4_i32 : i32
        %27 = arith.addi %14, %20 : i32
        %28 = arith.addi %15, %26 : i32
        affine.for %arg10 = 0 to 8 {
          affine.for %arg11 = 0 to 8 {
            affine.store %cst, %alloca_1[%arg10, %arg11] : memref<8x8xf32>
          }
        }
        %29 = arith.muli %27, %arg5 : i32
        %30 = arith.index_cast %20 : i32 to index
        %31 = "polygeist.subindex"(%alloca, %30) : (memref<128x8xf32>, index) -> memref<8xf32>
        %32 = arith.index_cast %23 : i32 to index
        %33 = arith.muli %32, %c4 : index
        %34 = arith.index_cast %33 : index to i64
        %35 = "polygeist.memref2pointer"(%31) : (memref<8xf32>) -> !llvm.ptr
        %36 = llvm.getelementptr %35[%34] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %37 = arith.index_cast %24 : i32 to index
        %38 = "polygeist.subindex"(%alloca_0, %37) : (memref<8x128xf32>, index) -> memref<128xf32>
        %39 = arith.index_cast %26 : i32 to index
        %40 = arith.muli %39, %c4 : index
        %41 = arith.index_cast %40 : index to i64
        %42 = "polygeist.memref2pointer"(%38) : (memref<128xf32>) -> !llvm.ptr
        %43 = llvm.getelementptr %42[%41] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %44 = llvm.getelementptr %36[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %45 = llvm.getelementptr %36[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %46 = llvm.getelementptr %36[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %47 = llvm.getelementptr %43[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %48 = llvm.getelementptr %43[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %49 = llvm.getelementptr %43[3] : (!llvm.ptr) -> !llvm.ptr, f32
        affine.for %arg10 = 0 to %8 {
          %54 = arith.index_cast %arg10 : index to i32
          %55 = arith.muli %54, %c8_i32 : i32
          %56 = arith.addi %55, %23 : i32
          %57 = arith.addi %29, %56 : i32
          %58 = arith.index_cast %57 : i32 to index
          %59 = arith.muli %58, %c4 : index
          %60 = arith.index_cast %59 : index to i64
          %61 = llvm.getelementptr %9[%60] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %62 = llvm.load %61 : !llvm.ptr -> f32
          llvm.store %62, %36 : f32, !llvm.ptr
          %63 = llvm.getelementptr %61[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %64 = llvm.load %63 : !llvm.ptr -> f32
          llvm.store %64, %44 : f32, !llvm.ptr
          %65 = llvm.getelementptr %61[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %66 = llvm.load %65 : !llvm.ptr -> f32
          llvm.store %66, %45 : f32, !llvm.ptr
          %67 = llvm.getelementptr %61[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %68 = llvm.load %67 : !llvm.ptr -> f32
          llvm.store %68, %46 : f32, !llvm.ptr
          %69 = arith.addi %55, %24 : i32
          %70 = arith.muli %69, %arg4 : i32
          %71 = arith.addi %70, %28 : i32
          %72 = arith.index_cast %71 : i32 to index
          %73 = arith.muli %72, %c4 : index
          %74 = arith.index_cast %73 : index to i64
          %75 = llvm.getelementptr %10[%74] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %76 = llvm.load %75 : !llvm.ptr -> f32
          llvm.store %76, %43 : f32, !llvm.ptr
          %77 = llvm.getelementptr %75[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %78 = llvm.load %77 : !llvm.ptr -> f32
          llvm.store %78, %47 : f32, !llvm.ptr
          %79 = llvm.getelementptr %75[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %80 = llvm.load %79 : !llvm.ptr -> f32
          llvm.store %80, %48 : f32, !llvm.ptr
          %81 = llvm.getelementptr %75[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %82 = llvm.load %81 : !llvm.ptr -> f32
          llvm.store %82, %49 : f32, !llvm.ptr
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
          affine.for %arg11 = 0 to 8 {
            affine.for %arg12 = 0 to 8 {
              %83 = affine.load %alloca[%arg12 + %arg9 * 8, %arg11] : memref<128x8xf32>
              affine.for %arg13 = 0 to 8 {
                %84 = affine.load %alloca_0[%arg11, %arg13 + %arg8 * 8] : memref<8x128xf32>
                %85 = arith.mulf %83, %84 : f32
                %86 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                %87 = arith.addf %86, %85 : f32
                affine.store %87, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
              }
            }
          }
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        }
        %50 = arith.muli %17, %c8_i32 : i32
        %51 = arith.addi %14, %50 : i32
        %52 = arith.muli %16, %c8_i32 : i32
        %53 = arith.addi %15, %52 : i32
        affine.for %arg10 = 0 to 8 {
          %54 = arith.index_cast %arg10 : index to i32
          %55 = arith.addi %51, %54 : i32
          %56 = arith.muli %55, %arg4 : i32
          %57 = "polygeist.subindex"(%alloca_1, %arg10) : (memref<8x8xf32>, index) -> memref<8xf32>
          %58 = "polygeist.memref2pointer"(%57) : (memref<8xf32>) -> !llvm.ptr
          affine.for %arg11 = 0 to 8 step 4 {
            %59 = arith.index_cast %arg11 : index to i32
            %60 = arith.addi %53, %59 : i32
            %61 = arith.addi %56, %60 : i32
            %62 = arith.index_cast %61 : i32 to index
            %63 = arith.muli %62, %c4 : index
            %64 = arith.index_cast %63 : index to i64
            %65 = llvm.getelementptr %11[%64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %66 = arith.muli %arg11, %c4 : index
            %67 = arith.index_cast %66 : index to i64
            %68 = llvm.getelementptr %58[%67] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %69 = llvm.load %68 : !llvm.ptr -> f32
            llvm.store %69, %65 : f32, !llvm.ptr
            %70 = llvm.getelementptr %68[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %71 = llvm.load %70 : !llvm.ptr -> f32
            %72 = llvm.getelementptr %65[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %71, %72 : f32, !llvm.ptr
            %73 = llvm.getelementptr %68[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %74 = llvm.load %73 : !llvm.ptr -> f32
            %75 = llvm.getelementptr %65[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %74, %75 : f32, !llvm.ptr
            %76 = llvm.getelementptr %68[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %77 = llvm.load %76 : !llvm.ptr -> f32
            %78 = llvm.getelementptr %65[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %77, %78 : f32, !llvm.ptr
          }
        }
      }
    }
    return
  }
}
