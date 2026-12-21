// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c16_i32 = arith.constant 16 : i32
    %c15_i32 = arith.constant 15 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c63_i32 = arith.constant 63 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = arith.addi %arg4, %c63_i32 : i32
    %1 = arith.divsi %0, %c64_i32 : i32
    %2 = arith.addi %arg3, %c63_i32 : i32
    %3 = arith.divsi %2, %c64_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    %6 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %7 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %8 = arith.addi %arg5, %c15_i32 : i32
    %9 = arith.divsi %8, %c16_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %alloca = memref.alloca() : memref<2x16x64xf32>
      %alloca_0 = memref.alloca() : memref<2x16x64xf32>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %12 = arith.index_cast %arg6 : index to i32
      %13 = arith.index_cast %arg7 : index to i32
      %14 = arith.muli %13, %c64_i32 : i32
      %15 = arith.muli %12, %c64_i32 : i32
      %16 = "polygeist.subindex"(%alloca_0, %c0) : (memref<2x16x64xf32>, index) -> memref<16x64xf32>
      %17 = "polygeist.subindex"(%alloca, %c1) : (memref<2x16x64xf32>, index) -> memref<16x64xf32>
      %18 = "polygeist.subindex"(%alloca_0, %c1) : (memref<2x16x64xf32>, index) -> memref<16x64xf32>
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 8) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x4xf32>
        %alloca_2 = memref.alloca() : memref<4xf32>
        %alloca_3 = memref.alloca() : memref<8xf32>
        %alloca_4 = memref.alloca() : memref<8xf32>
        %19 = arith.index_cast %arg8 : index to i32
        %20 = arith.index_cast %arg9 : index to i32
        %21 = arith.muli %20, %c16_i32 : i32
        %22 = arith.addi %21, %19 : i32
        affine.for %arg10 = 0 to 8 {
          affine.for %arg11 = 0 to 4 {
            affine.store %cst, %alloca_1[%arg10, %arg11] : memref<8x4xf32>
          }
        }
        %23 = arith.divsi %22, %c2_i32 : i32
        %24 = arith.remsi %22, %c2_i32 : i32
        %25 = arith.cmpi eq, %24, %c0_i32 : i32
        %26 = arith.select %25, %c0_i32, %c8_i32 : i32
        %27 = arith.index_cast %26 : i32 to index
        %28 = arith.divsi %22, %c8_i32 : i32
        %29 = arith.remsi %22, %c8_i32 : i32
        %30 = arith.muli %29, %c8_i32 : i32
        %31 = arith.addi %14, %23 : i32
        %32 = arith.addi %15, %30 : i32
        %33 = arith.muli %31, %arg5 : i32
        %34 = arith.addi %33, %26 : i32
        %35 = arith.muli %28, %arg4 : i32
        %36 = arith.addi %35, %32 : i32
        %37 = arith.index_cast %28 : i32 to index
        %38 = "polygeist.subindex"(%16, %37) : (memref<16x64xf32>, index) -> memref<64xf32>
        %39 = "polygeist.memref2pointer"(%38) : (memref<64xf32>) -> !llvm.ptr
        affine.for %arg10 = 0 to 8 step 4 {
          %68 = arith.index_cast %arg10 : index to i32
          %69 = arith.addi %30, %68 : i32
          %70 = arith.index_cast %69 : i32 to index
          %71 = arith.muli %70, %c4 : index
          %72 = arith.index_cast %71 : index to i64
          %73 = llvm.getelementptr %39[%72] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %74 = arith.addi %36, %68 : i32
          %75 = arith.index_cast %74 : i32 to index
          %76 = arith.muli %75, %c4 : index
          %77 = arith.index_cast %76 : index to i64
          %78 = llvm.getelementptr %6[%77] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %79 = llvm.load %78 : !llvm.ptr -> f32
          llvm.store %79, %73 : f32, !llvm.ptr
          %80 = llvm.getelementptr %78[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %81 = llvm.load %80 : !llvm.ptr -> f32
          %82 = llvm.getelementptr %73[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %81, %82 : f32, !llvm.ptr
          %83 = llvm.getelementptr %78[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %84 = llvm.load %83 : !llvm.ptr -> f32
          %85 = llvm.getelementptr %73[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %84, %85 : f32, !llvm.ptr
          %86 = llvm.getelementptr %78[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %87 = llvm.load %86 : !llvm.ptr -> f32
          %88 = llvm.getelementptr %73[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %87, %88 : f32, !llvm.ptr
        }
        %40 = "polygeist.memref2pointer"(%alloca_4) : (memref<8xf32>) -> !llvm.ptr
        affine.for %arg10 = 0 to 8 step 4 {
          %68 = arith.index_cast %arg10 : index to i32
          %69 = arith.muli %arg10, %c4 : index
          %70 = arith.index_cast %69 : index to i64
          %71 = llvm.getelementptr %40[%70] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %72 = arith.addi %34, %68 : i32
          %73 = arith.index_cast %72 : i32 to index
          %74 = arith.muli %73, %c4 : index
          %75 = arith.index_cast %74 : index to i64
          %76 = llvm.getelementptr %7[%75] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %77 = llvm.load %76 : !llvm.ptr -> f32
          llvm.store %77, %71 : f32, !llvm.ptr
          %78 = llvm.getelementptr %76[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %79 = llvm.load %78 : !llvm.ptr -> f32
          %80 = llvm.getelementptr %71[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %79, %80 : f32, !llvm.ptr
          %81 = llvm.getelementptr %76[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %82 = llvm.load %81 : !llvm.ptr -> f32
          %83 = llvm.getelementptr %71[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %82, %83 : f32, !llvm.ptr
          %84 = llvm.getelementptr %76[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %85 = llvm.load %84 : !llvm.ptr -> f32
          %86 = llvm.getelementptr %71[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %85, %86 : f32, !llvm.ptr
        }
        %41 = arith.index_cast %23 : i32 to index
        affine.for %arg10 = 0 to 8 {
          %68 = affine.load %alloca_4[%arg10] : memref<8xf32>
          %69 = arith.addi %arg10, %27 : index
          memref.store %68, %alloca[%c0, %69, %41] : memref<2x16x64xf32>
        }
        "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        %42 = "polygeist.memref2pointer"(%alloca_3) : (memref<8xf32>) -> !llvm.ptr
        %43 = arith.muli %20, %c8_i32 : i32
        %44 = arith.index_cast %43 : i32 to index
        %45 = arith.muli %44, %c4 : index
        %46 = arith.index_cast %45 : index to i64
        %47 = llvm.getelementptr %42[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %48 = arith.addi %43, %c4_i32 : i32
        %49 = arith.index_cast %48 : i32 to index
        %50 = arith.muli %49, %c4 : index
        %51 = arith.index_cast %50 : index to i64
        %52 = "polygeist.memref2pointer"(%alloca_2) : (memref<4xf32>) -> !llvm.ptr
        %53 = arith.muli %19, %c4_i32 : i32
        %54 = arith.index_cast %53 : i32 to index
        %55 = arith.muli %54, %c4 : index
        %56 = arith.index_cast %55 : index to i64
        %57 = llvm.getelementptr %42[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %58 = llvm.getelementptr %42[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %59 = llvm.getelementptr %42[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %60 = llvm.getelementptr %47[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %61 = llvm.getelementptr %47[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %62 = llvm.getelementptr %47[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %63 = llvm.getelementptr %52[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %64 = llvm.getelementptr %52[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %65 = llvm.getelementptr %52[3] : (!llvm.ptr) -> !llvm.ptr, f32
        affine.for %arg10 = 1 to %10 {
          %68 = arith.index_cast %arg10 : index to i32
          %69 = arith.addi %68, %c-1_i32 : i32
          %70 = arith.andi %69, %c1_i32 : i32
          %71 = arith.andi %68, %c1_i32 : i32
          %72 = arith.muli %68, %c16_i32 : i32
          %73 = arith.addi %72, %26 : i32
          %74 = arith.addi %33, %73 : i32
          %75 = arith.addi %72, %28 : i32
          %76 = arith.muli %75, %arg4 : i32
          %77 = arith.addi %76, %32 : i32
          %78 = arith.index_cast %71 : i32 to index
          %79 = "polygeist.subindex"(%alloca_0, %78) : (memref<2x16x64xf32>, index) -> memref<16x64xf32>
          %80 = "polygeist.subindex"(%79, %37) : (memref<16x64xf32>, index) -> memref<64xf32>
          %81 = "polygeist.memref2pointer"(%80) : (memref<64xf32>) -> !llvm.ptr
          affine.for %arg11 = 0 to 8 step 4 {
            %85 = arith.index_cast %arg11 : index to i32
            %86 = arith.addi %30, %85 : i32
            %87 = arith.index_cast %86 : i32 to index
            %88 = arith.muli %87, %c4 : index
            %89 = arith.index_cast %88 : index to i64
            %90 = llvm.getelementptr %81[%89] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %91 = arith.addi %77, %85 : i32
            %92 = arith.index_cast %91 : i32 to index
            %93 = arith.muli %92, %c4 : index
            %94 = arith.index_cast %93 : index to i64
            %95 = llvm.getelementptr %6[%94] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %96 = llvm.load %95 : !llvm.ptr -> f32
            llvm.store %96, %90 : f32, !llvm.ptr
            %97 = llvm.getelementptr %95[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %98 = llvm.load %97 : !llvm.ptr -> f32
            %99 = llvm.getelementptr %90[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %98, %99 : f32, !llvm.ptr
            %100 = llvm.getelementptr %95[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %101 = llvm.load %100 : !llvm.ptr -> f32
            %102 = llvm.getelementptr %90[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %101, %102 : f32, !llvm.ptr
            %103 = llvm.getelementptr %95[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %104 = llvm.load %103 : !llvm.ptr -> f32
            %105 = llvm.getelementptr %90[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %104, %105 : f32, !llvm.ptr
          }
          affine.for %arg11 = 0 to 8 step 4 {
            %85 = arith.index_cast %arg11 : index to i32
            %86 = arith.muli %arg11, %c4 : index
            %87 = arith.index_cast %86 : index to i64
            %88 = llvm.getelementptr %40[%87] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %89 = arith.addi %74, %85 : i32
            %90 = arith.index_cast %89 : i32 to index
            %91 = arith.muli %90, %c4 : index
            %92 = arith.index_cast %91 : index to i64
            %93 = llvm.getelementptr %7[%92] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %94 = llvm.load %93 : !llvm.ptr -> f32
            llvm.store %94, %88 : f32, !llvm.ptr
            %95 = llvm.getelementptr %93[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %96 = llvm.load %95 : !llvm.ptr -> f32
            %97 = llvm.getelementptr %88[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %96, %97 : f32, !llvm.ptr
            %98 = llvm.getelementptr %93[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %99 = llvm.load %98 : !llvm.ptr -> f32
            %100 = llvm.getelementptr %88[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %99, %100 : f32, !llvm.ptr
            %101 = llvm.getelementptr %93[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %102 = llvm.load %101 : !llvm.ptr -> f32
            %103 = llvm.getelementptr %88[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %102, %103 : f32, !llvm.ptr
          }
          %82 = arith.index_cast %70 : i32 to index
          %83 = "polygeist.subindex"(%alloca, %82) : (memref<2x16x64xf32>, index) -> memref<16x64xf32>
          %84 = "polygeist.subindex"(%alloca_0, %82) : (memref<2x16x64xf32>, index) -> memref<16x64xf32>
          affine.for %arg11 = 0 to 16 {
            %85 = "polygeist.subindex"(%83, %arg11) : (memref<16x64xf32>, index) -> memref<64xf32>
            %86 = "polygeist.memref2pointer"(%85) : (memref<64xf32>) -> !llvm.ptr
            %87 = llvm.getelementptr %86[%46] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %88 = llvm.load %87 : !llvm.ptr -> f32
            llvm.store %88, %42 : f32, !llvm.ptr
            %89 = llvm.getelementptr %87[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %90 = llvm.load %89 : !llvm.ptr -> f32
            llvm.store %90, %57 : f32, !llvm.ptr
            %91 = llvm.getelementptr %87[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %92 = llvm.load %91 : !llvm.ptr -> f32
            llvm.store %92, %58 : f32, !llvm.ptr
            %93 = llvm.getelementptr %87[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %94 = llvm.load %93 : !llvm.ptr -> f32
            llvm.store %94, %59 : f32, !llvm.ptr
            %95 = llvm.getelementptr %86[%51] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %96 = llvm.load %95 : !llvm.ptr -> f32
            llvm.store %96, %47 : f32, !llvm.ptr
            %97 = llvm.getelementptr %95[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %98 = llvm.load %97 : !llvm.ptr -> f32
            llvm.store %98, %60 : f32, !llvm.ptr
            %99 = llvm.getelementptr %95[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %100 = llvm.load %99 : !llvm.ptr -> f32
            llvm.store %100, %61 : f32, !llvm.ptr
            %101 = llvm.getelementptr %95[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %102 = llvm.load %101 : !llvm.ptr -> f32
            llvm.store %102, %62 : f32, !llvm.ptr
            %103 = "polygeist.subindex"(%84, %arg11) : (memref<16x64xf32>, index) -> memref<64xf32>
            %104 = "polygeist.memref2pointer"(%103) : (memref<64xf32>) -> !llvm.ptr
            %105 = llvm.getelementptr %104[%56] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %106 = llvm.load %105 : !llvm.ptr -> f32
            llvm.store %106, %52 : f32, !llvm.ptr
            %107 = llvm.getelementptr %105[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %108 = llvm.load %107 : !llvm.ptr -> f32
            llvm.store %108, %63 : f32, !llvm.ptr
            %109 = llvm.getelementptr %105[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %110 = llvm.load %109 : !llvm.ptr -> f32
            llvm.store %110, %64 : f32, !llvm.ptr
            %111 = llvm.getelementptr %105[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %112 = llvm.load %111 : !llvm.ptr -> f32
            llvm.store %112, %65 : f32, !llvm.ptr
            affine.for %arg12 = 0 to 8 {
              affine.for %arg13 = 0 to 4 {
                %113 = affine.load %alloca_3[%arg12] : memref<8xf32>
                %114 = affine.load %alloca_2[%arg13] : memref<4xf32>
                %115 = affine.load %alloca_1[%arg12, %arg13] : memref<8x4xf32>
                %116 = func.call @__nv_fmaf_rn(%113, %114, %115) : (f32, f32, f32) -> f32
                affine.store %116, %alloca_1[%arg12, %arg13] : memref<8x4xf32>
              }
            }
          }
          affine.for %arg11 = 0 to 8 {
            %85 = arith.index_cast %arg11 : index to i32
            %86 = arith.addi %26, %85 : i32
            %87 = arith.index_cast %86 : i32 to index
            %88 = affine.load %alloca_4[%arg11] : memref<8xf32>
            memref.store %88, %alloca[%78, %87, %41] : memref<2x16x64xf32>
          }
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        }
        affine.for %arg10 = 0 to 16 {
          %68 = "polygeist.subindex"(%17, %arg10) : (memref<16x64xf32>, index) -> memref<64xf32>
          %69 = "polygeist.memref2pointer"(%68) : (memref<64xf32>) -> !llvm.ptr
          %70 = llvm.getelementptr %69[%46] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %71 = llvm.load %70 : !llvm.ptr -> f32
          llvm.store %71, %42 : f32, !llvm.ptr
          %72 = llvm.getelementptr %70[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %73 = llvm.load %72 : !llvm.ptr -> f32
          llvm.store %73, %57 : f32, !llvm.ptr
          %74 = llvm.getelementptr %70[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %75 = llvm.load %74 : !llvm.ptr -> f32
          llvm.store %75, %58 : f32, !llvm.ptr
          %76 = llvm.getelementptr %70[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %77 = llvm.load %76 : !llvm.ptr -> f32
          llvm.store %77, %59 : f32, !llvm.ptr
          %78 = llvm.getelementptr %69[%51] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %79 = llvm.load %78 : !llvm.ptr -> f32
          llvm.store %79, %47 : f32, !llvm.ptr
          %80 = llvm.getelementptr %78[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %81 = llvm.load %80 : !llvm.ptr -> f32
          llvm.store %81, %60 : f32, !llvm.ptr
          %82 = llvm.getelementptr %78[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %83 = llvm.load %82 : !llvm.ptr -> f32
          llvm.store %83, %61 : f32, !llvm.ptr
          %84 = llvm.getelementptr %78[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %85 = llvm.load %84 : !llvm.ptr -> f32
          llvm.store %85, %62 : f32, !llvm.ptr
          %86 = "polygeist.subindex"(%18, %arg10) : (memref<16x64xf32>, index) -> memref<64xf32>
          %87 = "polygeist.memref2pointer"(%86) : (memref<64xf32>) -> !llvm.ptr
          %88 = llvm.getelementptr %87[%56] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %89 = llvm.load %88 : !llvm.ptr -> f32
          llvm.store %89, %52 : f32, !llvm.ptr
          %90 = llvm.getelementptr %88[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %91 = llvm.load %90 : !llvm.ptr -> f32
          llvm.store %91, %63 : f32, !llvm.ptr
          %92 = llvm.getelementptr %88[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %93 = llvm.load %92 : !llvm.ptr -> f32
          llvm.store %93, %64 : f32, !llvm.ptr
          %94 = llvm.getelementptr %88[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %95 = llvm.load %94 : !llvm.ptr -> f32
          llvm.store %95, %65 : f32, !llvm.ptr
          affine.for %arg11 = 0 to 8 {
            affine.for %arg12 = 0 to 4 {
              %96 = affine.load %alloca_3[%arg11] : memref<8xf32>
              %97 = affine.load %alloca_2[%arg12] : memref<4xf32>
              %98 = affine.load %alloca_1[%arg11, %arg12] : memref<8x4xf32>
              %99 = func.call @__nv_fmaf_rn(%96, %97, %98) : (f32, f32, f32) -> f32
              affine.store %99, %alloca_1[%arg11, %arg12] : memref<8x4xf32>
            }
          }
        }
        %66 = arith.addi %14, %43 : i32
        %67 = arith.addi %15, %53 : i32
        affine.for %arg10 = 0 to 8 {
          %68 = arith.index_cast %arg10 : index to i32
          %69 = arith.addi %66, %68 : i32
          %70 = arith.muli %69, %arg4 : i32
          %71 = arith.addi %70, %67 : i32
          %72 = arith.index_cast %71 : i32 to index
          %73 = arith.muli %72, %c4 : index
          %74 = arith.index_cast %73 : index to i64
          %75 = llvm.getelementptr %11[%74] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %76 = "polygeist.subindex"(%alloca_1, %arg10) : (memref<8x4xf32>, index) -> memref<4xf32>
          %77 = "polygeist.memref2pointer"(%76) : (memref<4xf32>) -> !llvm.ptr
          %78 = llvm.load %77 : !llvm.ptr -> f32
          llvm.store %78, %75 : f32, !llvm.ptr
          %79 = llvm.getelementptr %77[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %80 = llvm.load %79 : !llvm.ptr -> f32
          %81 = llvm.getelementptr %75[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %80, %81 : f32, !llvm.ptr
          %82 = llvm.getelementptr %77[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %83 = llvm.load %82 : !llvm.ptr -> f32
          %84 = llvm.getelementptr %75[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %83, %84 : f32, !llvm.ptr
          %85 = llvm.getelementptr %77[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %86 = llvm.load %85 : !llvm.ptr -> f32
          %87 = llvm.getelementptr %75[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %86, %87 : f32, !llvm.ptr
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf_rn(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
