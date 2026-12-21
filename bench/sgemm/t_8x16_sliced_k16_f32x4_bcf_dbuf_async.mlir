// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c16_i32 = arith.constant 16 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c15_i32 = arith.constant 15 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c127_i32 = arith.constant 127 : i32
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.addi %arg4, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.addi %arg3, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    %6 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %7 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %8 = arith.addi %arg5, %c15_i32 : i32
    %9 = arith.divsi %8, %c16_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %alloca = memref.alloca() : memref<2x16x128xf32>
      %alloca_0 = memref.alloca() : memref<2x16x256xf32>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %12 = arith.index_cast %arg6 : index to i32
      %13 = arith.index_cast %arg7 : index to i32
      %14 = arith.muli %13, %c128_i32 : i32
      %15 = arith.muli %12, %c256_i32 : i32
      %16 = "polygeist.subindex"(%alloca_0, %c0) : (memref<2x16x256xf32>, index) -> memref<16x256xf32>
      %17 = "polygeist.subindex"(%alloca, %c1) : (memref<2x16x128xf32>, index) -> memref<16x128xf32>
      %18 = "polygeist.subindex"(%alloca_0, %c1) : (memref<2x16x256xf32>, index) -> memref<16x256xf32>
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 16) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x16xf32>
        %alloca_2 = memref.alloca() : memref<16xf32>
        %alloca_3 = memref.alloca() : memref<8xf32>
        %alloca_4 = memref.alloca() : memref<8xf32>
        %19 = arith.index_cast %arg8 : index to i32
        %20 = arith.index_cast %arg9 : index to i32
        %21 = arith.muli %20, %c16_i32 : i32
        %22 = arith.addi %21, %19 : i32
        affine.for %arg10 = 0 to 8 {
          affine.for %arg11 = 0 to 16 {
            affine.store %cst, %alloca_1[%arg10, %arg11] : memref<8x16xf32>
          }
        }
        %23 = arith.divsi %22, %c2_i32 : i32
        %24 = arith.remsi %22, %c2_i32 : i32
        %25 = arith.cmpi eq, %24, %c0_i32 : i32
        %26 = arith.select %25, %c0_i32, %c8_i32 : i32
        %27 = arith.index_cast %26 : i32 to index
        %28 = arith.divsi %22, %c16_i32 : i32
        %29 = arith.remsi %22, %c16_i32 : i32
        %30 = arith.muli %29, %c16_i32 : i32
        %31 = arith.addi %14, %23 : i32
        %32 = arith.addi %15, %30 : i32
        %33 = arith.muli %31, %arg5 : i32
        %34 = arith.addi %33, %26 : i32
        %35 = arith.muli %28, %arg4 : i32
        %36 = arith.addi %35, %32 : i32
        %37 = arith.index_cast %28 : i32 to index
        %38 = "polygeist.subindex"(%16, %37) : (memref<16x256xf32>, index) -> memref<256xf32>
        %39 = "polygeist.memref2pointer"(%38) : (memref<256xf32>) -> !llvm.ptr
        affine.for %arg10 = 0 to 16 step 4 {
          %48 = arith.index_cast %arg10 : index to i32
          %49 = arith.addi %30, %48 : i32
          %50 = arith.index_cast %49 : i32 to index
          %51 = arith.muli %50, %c4 : index
          %52 = arith.index_cast %51 : index to i64
          %53 = llvm.getelementptr %39[%52] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %54 = arith.addi %36, %48 : i32
          %55 = arith.index_cast %54 : i32 to index
          %56 = arith.muli %55, %c4 : index
          %57 = arith.index_cast %56 : index to i64
          %58 = llvm.getelementptr %6[%57] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %59 = llvm.load %58 : !llvm.ptr -> f32
          llvm.store %59, %53 : f32, !llvm.ptr
          %60 = llvm.getelementptr %58[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %61 = llvm.load %60 : !llvm.ptr -> f32
          %62 = llvm.getelementptr %53[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %61, %62 : f32, !llvm.ptr
          %63 = llvm.getelementptr %58[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %64 = llvm.load %63 : !llvm.ptr -> f32
          %65 = llvm.getelementptr %53[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %64, %65 : f32, !llvm.ptr
          %66 = llvm.getelementptr %58[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %67 = llvm.load %66 : !llvm.ptr -> f32
          %68 = llvm.getelementptr %53[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %67, %68 : f32, !llvm.ptr
        }
        %40 = "polygeist.memref2pointer"(%alloca_4) : (memref<8xf32>) -> !llvm.ptr
        affine.for %arg10 = 0 to 8 step 4 {
          %48 = arith.index_cast %arg10 : index to i32
          %49 = arith.muli %arg10, %c4 : index
          %50 = arith.index_cast %49 : index to i64
          %51 = llvm.getelementptr %40[%50] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %52 = arith.addi %34, %48 : i32
          %53 = arith.index_cast %52 : i32 to index
          %54 = arith.muli %53, %c4 : index
          %55 = arith.index_cast %54 : index to i64
          %56 = llvm.getelementptr %7[%55] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %57 = llvm.load %56 : !llvm.ptr -> f32
          llvm.store %57, %51 : f32, !llvm.ptr
          %58 = llvm.getelementptr %56[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %59 = llvm.load %58 : !llvm.ptr -> f32
          %60 = llvm.getelementptr %51[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %59, %60 : f32, !llvm.ptr
          %61 = llvm.getelementptr %56[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %62 = llvm.load %61 : !llvm.ptr -> f32
          %63 = llvm.getelementptr %51[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %62, %63 : f32, !llvm.ptr
          %64 = llvm.getelementptr %56[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %65 = llvm.load %64 : !llvm.ptr -> f32
          %66 = llvm.getelementptr %51[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %65, %66 : f32, !llvm.ptr
        }
        %41 = arith.index_cast %23 : i32 to index
        affine.for %arg10 = 0 to 8 {
          %48 = affine.load %alloca_4[%arg10] : memref<8xf32>
          %49 = arith.addi %arg10, %27 : index
          memref.store %48, %alloca[%c0, %49, %41] : memref<2x16x128xf32>
        }
        "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        %42 = "polygeist.memref2pointer"(%alloca_3) : (memref<8xf32>) -> !llvm.ptr
        %43 = arith.muli %20, %c8_i32 : i32
        %44 = "polygeist.memref2pointer"(%alloca_2) : (memref<16xf32>) -> !llvm.ptr
        %45 = arith.muli %19, %c16_i32 : i32
        affine.for %arg10 = 1 to %10 {
          %48 = arith.index_cast %arg10 : index to i32
          %49 = arith.addi %48, %c-1_i32 : i32
          %50 = arith.andi %49, %c1_i32 : i32
          %51 = arith.andi %48, %c1_i32 : i32
          %52 = arith.muli %48, %c16_i32 : i32
          %53 = arith.addi %52, %26 : i32
          %54 = arith.addi %33, %53 : i32
          %55 = arith.addi %52, %28 : i32
          %56 = arith.muli %55, %arg4 : i32
          %57 = arith.addi %56, %32 : i32
          %58 = arith.index_cast %51 : i32 to index
          %59 = "polygeist.subindex"(%alloca_0, %58) : (memref<2x16x256xf32>, index) -> memref<16x256xf32>
          %60 = "polygeist.subindex"(%59, %37) : (memref<16x256xf32>, index) -> memref<256xf32>
          %61 = "polygeist.memref2pointer"(%60) : (memref<256xf32>) -> !llvm.ptr
          affine.for %arg11 = 0 to 16 step 4 {
            %65 = arith.index_cast %arg11 : index to i32
            %66 = arith.addi %30, %65 : i32
            %67 = arith.index_cast %66 : i32 to index
            %68 = arith.muli %67, %c4 : index
            %69 = arith.index_cast %68 : index to i64
            %70 = llvm.getelementptr %61[%69] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %71 = arith.addi %57, %65 : i32
            %72 = arith.index_cast %71 : i32 to index
            %73 = arith.muli %72, %c4 : index
            %74 = arith.index_cast %73 : index to i64
            %75 = llvm.getelementptr %6[%74] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %76 = llvm.load %75 : !llvm.ptr -> f32
            llvm.store %76, %70 : f32, !llvm.ptr
            %77 = llvm.getelementptr %75[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %78 = llvm.load %77 : !llvm.ptr -> f32
            %79 = llvm.getelementptr %70[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %78, %79 : f32, !llvm.ptr
            %80 = llvm.getelementptr %75[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %81 = llvm.load %80 : !llvm.ptr -> f32
            %82 = llvm.getelementptr %70[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %81, %82 : f32, !llvm.ptr
            %83 = llvm.getelementptr %75[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %84 = llvm.load %83 : !llvm.ptr -> f32
            %85 = llvm.getelementptr %70[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %84, %85 : f32, !llvm.ptr
          }
          affine.for %arg11 = 0 to 8 step 4 {
            %65 = arith.index_cast %arg11 : index to i32
            %66 = arith.muli %arg11, %c4 : index
            %67 = arith.index_cast %66 : index to i64
            %68 = llvm.getelementptr %40[%67] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %69 = arith.addi %54, %65 : i32
            %70 = arith.index_cast %69 : i32 to index
            %71 = arith.muli %70, %c4 : index
            %72 = arith.index_cast %71 : index to i64
            %73 = llvm.getelementptr %7[%72] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %74 = llvm.load %73 : !llvm.ptr -> f32
            llvm.store %74, %68 : f32, !llvm.ptr
            %75 = llvm.getelementptr %73[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %76 = llvm.load %75 : !llvm.ptr -> f32
            %77 = llvm.getelementptr %68[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %76, %77 : f32, !llvm.ptr
            %78 = llvm.getelementptr %73[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %79 = llvm.load %78 : !llvm.ptr -> f32
            %80 = llvm.getelementptr %68[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %79, %80 : f32, !llvm.ptr
            %81 = llvm.getelementptr %73[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %82 = llvm.load %81 : !llvm.ptr -> f32
            %83 = llvm.getelementptr %68[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %82, %83 : f32, !llvm.ptr
          }
          %62 = arith.index_cast %50 : i32 to index
          %63 = "polygeist.subindex"(%alloca, %62) : (memref<2x16x128xf32>, index) -> memref<16x128xf32>
          %64 = "polygeist.subindex"(%alloca_0, %62) : (memref<2x16x256xf32>, index) -> memref<16x256xf32>
          affine.for %arg11 = 0 to 16 {
            %65 = "polygeist.subindex"(%63, %arg11) : (memref<16x128xf32>, index) -> memref<128xf32>
            %66 = "polygeist.memref2pointer"(%65) : (memref<128xf32>) -> !llvm.ptr
            affine.for %arg12 = 0 to 8 step 4 {
              %69 = arith.index_cast %arg12 : index to i32
              %70 = arith.muli %arg12, %c4 : index
              %71 = arith.index_cast %70 : index to i64
              %72 = llvm.getelementptr %42[%71] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %73 = arith.addi %43, %69 : i32
              %74 = arith.index_cast %73 : i32 to index
              %75 = arith.muli %74, %c4 : index
              %76 = arith.index_cast %75 : index to i64
              %77 = llvm.getelementptr %66[%76] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %78 = llvm.load %77 : !llvm.ptr -> f32
              llvm.store %78, %72 : f32, !llvm.ptr
              %79 = llvm.getelementptr %77[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %80 = llvm.load %79 : !llvm.ptr -> f32
              %81 = llvm.getelementptr %72[1] : (!llvm.ptr) -> !llvm.ptr, f32
              llvm.store %80, %81 : f32, !llvm.ptr
              %82 = llvm.getelementptr %77[2] : (!llvm.ptr) -> !llvm.ptr, f32
              %83 = llvm.load %82 : !llvm.ptr -> f32
              %84 = llvm.getelementptr %72[2] : (!llvm.ptr) -> !llvm.ptr, f32
              llvm.store %83, %84 : f32, !llvm.ptr
              %85 = llvm.getelementptr %77[3] : (!llvm.ptr) -> !llvm.ptr, f32
              %86 = llvm.load %85 : !llvm.ptr -> f32
              %87 = llvm.getelementptr %72[3] : (!llvm.ptr) -> !llvm.ptr, f32
              llvm.store %86, %87 : f32, !llvm.ptr
            }
            %67 = "polygeist.subindex"(%64, %arg11) : (memref<16x256xf32>, index) -> memref<256xf32>
            %68 = "polygeist.memref2pointer"(%67) : (memref<256xf32>) -> !llvm.ptr
            affine.for %arg12 = 0 to 16 step 4 {
              %69 = arith.index_cast %arg12 : index to i32
              %70 = arith.muli %arg12, %c4 : index
              %71 = arith.index_cast %70 : index to i64
              %72 = llvm.getelementptr %44[%71] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %73 = arith.addi %45, %69 : i32
              %74 = arith.index_cast %73 : i32 to index
              %75 = arith.muli %74, %c4 : index
              %76 = arith.index_cast %75 : index to i64
              %77 = llvm.getelementptr %68[%76] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %78 = llvm.load %77 : !llvm.ptr -> f32
              llvm.store %78, %72 : f32, !llvm.ptr
              %79 = llvm.getelementptr %77[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %80 = llvm.load %79 : !llvm.ptr -> f32
              %81 = llvm.getelementptr %72[1] : (!llvm.ptr) -> !llvm.ptr, f32
              llvm.store %80, %81 : f32, !llvm.ptr
              %82 = llvm.getelementptr %77[2] : (!llvm.ptr) -> !llvm.ptr, f32
              %83 = llvm.load %82 : !llvm.ptr -> f32
              %84 = llvm.getelementptr %72[2] : (!llvm.ptr) -> !llvm.ptr, f32
              llvm.store %83, %84 : f32, !llvm.ptr
              %85 = llvm.getelementptr %77[3] : (!llvm.ptr) -> !llvm.ptr, f32
              %86 = llvm.load %85 : !llvm.ptr -> f32
              %87 = llvm.getelementptr %72[3] : (!llvm.ptr) -> !llvm.ptr, f32
              llvm.store %86, %87 : f32, !llvm.ptr
            }
            affine.for %arg12 = 0 to 8 {
              affine.for %arg13 = 0 to 16 {
                %69 = affine.load %alloca_3[%arg12] : memref<8xf32>
                %70 = affine.load %alloca_2[%arg13] : memref<16xf32>
                %71 = affine.load %alloca_1[%arg12, %arg13] : memref<8x16xf32>
                %72 = func.call @__nv_fmaf_rn(%69, %70, %71) : (f32, f32, f32) -> f32
                affine.store %72, %alloca_1[%arg12, %arg13] : memref<8x16xf32>
              }
            }
          }
          affine.for %arg11 = 0 to 8 {
            %65 = arith.index_cast %arg11 : index to i32
            %66 = arith.addi %26, %65 : i32
            %67 = arith.index_cast %66 : i32 to index
            %68 = affine.load %alloca_4[%arg11] : memref<8xf32>
            memref.store %68, %alloca[%58, %67, %41] : memref<2x16x128xf32>
          }
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        }
        affine.for %arg10 = 0 to 16 {
          %48 = "polygeist.subindex"(%17, %arg10) : (memref<16x128xf32>, index) -> memref<128xf32>
          %49 = "polygeist.memref2pointer"(%48) : (memref<128xf32>) -> !llvm.ptr
          affine.for %arg11 = 0 to 8 step 4 {
            %52 = arith.index_cast %arg11 : index to i32
            %53 = arith.muli %arg11, %c4 : index
            %54 = arith.index_cast %53 : index to i64
            %55 = llvm.getelementptr %42[%54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %56 = arith.addi %43, %52 : i32
            %57 = arith.index_cast %56 : i32 to index
            %58 = arith.muli %57, %c4 : index
            %59 = arith.index_cast %58 : index to i64
            %60 = llvm.getelementptr %49[%59] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %61 = llvm.load %60 : !llvm.ptr -> f32
            llvm.store %61, %55 : f32, !llvm.ptr
            %62 = llvm.getelementptr %60[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %63 = llvm.load %62 : !llvm.ptr -> f32
            %64 = llvm.getelementptr %55[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %63, %64 : f32, !llvm.ptr
            %65 = llvm.getelementptr %60[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %66 = llvm.load %65 : !llvm.ptr -> f32
            %67 = llvm.getelementptr %55[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %66, %67 : f32, !llvm.ptr
            %68 = llvm.getelementptr %60[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %69 = llvm.load %68 : !llvm.ptr -> f32
            %70 = llvm.getelementptr %55[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %69, %70 : f32, !llvm.ptr
          }
          %50 = "polygeist.subindex"(%18, %arg10) : (memref<16x256xf32>, index) -> memref<256xf32>
          %51 = "polygeist.memref2pointer"(%50) : (memref<256xf32>) -> !llvm.ptr
          affine.for %arg11 = 0 to 16 step 4 {
            %52 = arith.index_cast %arg11 : index to i32
            %53 = arith.muli %arg11, %c4 : index
            %54 = arith.index_cast %53 : index to i64
            %55 = llvm.getelementptr %44[%54] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %56 = arith.addi %45, %52 : i32
            %57 = arith.index_cast %56 : i32 to index
            %58 = arith.muli %57, %c4 : index
            %59 = arith.index_cast %58 : index to i64
            %60 = llvm.getelementptr %51[%59] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %61 = llvm.load %60 : !llvm.ptr -> f32
            llvm.store %61, %55 : f32, !llvm.ptr
            %62 = llvm.getelementptr %60[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %63 = llvm.load %62 : !llvm.ptr -> f32
            %64 = llvm.getelementptr %55[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %63, %64 : f32, !llvm.ptr
            %65 = llvm.getelementptr %60[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %66 = llvm.load %65 : !llvm.ptr -> f32
            %67 = llvm.getelementptr %55[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %66, %67 : f32, !llvm.ptr
            %68 = llvm.getelementptr %60[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %69 = llvm.load %68 : !llvm.ptr -> f32
            %70 = llvm.getelementptr %55[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %69, %70 : f32, !llvm.ptr
          }
          affine.for %arg11 = 0 to 8 {
            affine.for %arg12 = 0 to 16 {
              %52 = affine.load %alloca_3[%arg11] : memref<8xf32>
              %53 = affine.load %alloca_2[%arg12] : memref<16xf32>
              %54 = affine.load %alloca_1[%arg11, %arg12] : memref<8x16xf32>
              %55 = func.call @__nv_fmaf_rn(%52, %53, %54) : (f32, f32, f32) -> f32
              affine.store %55, %alloca_1[%arg11, %arg12] : memref<8x16xf32>
            }
          }
        }
        %46 = arith.addi %14, %43 : i32
        %47 = arith.addi %15, %45 : i32
        affine.for %arg10 = 0 to 8 {
          %48 = arith.index_cast %arg10 : index to i32
          %49 = arith.addi %46, %48 : i32
          %50 = arith.muli %49, %arg4 : i32
          %51 = "polygeist.subindex"(%alloca_1, %arg10) : (memref<8x16xf32>, index) -> memref<16xf32>
          %52 = "polygeist.memref2pointer"(%51) : (memref<16xf32>) -> !llvm.ptr
          affine.for %arg11 = 0 to 16 step 4 {
            %53 = arith.index_cast %arg11 : index to i32
            %54 = arith.addi %47, %53 : i32
            %55 = arith.addi %50, %54 : i32
            %56 = arith.index_cast %55 : i32 to index
            %57 = arith.muli %56, %c4 : index
            %58 = arith.index_cast %57 : index to i64
            %59 = llvm.getelementptr %11[%58] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %60 = arith.muli %arg11, %c4 : index
            %61 = arith.index_cast %60 : index to i64
            %62 = llvm.getelementptr %52[%61] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %63 = llvm.load %62 : !llvm.ptr -> f32
            llvm.store %63, %59 : f32, !llvm.ptr
            %64 = llvm.getelementptr %62[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %65 = llvm.load %64 : !llvm.ptr -> f32
            %66 = llvm.getelementptr %59[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %65, %66 : f32, !llvm.ptr
            %67 = llvm.getelementptr %62[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %68 = llvm.load %67 : !llvm.ptr -> f32
            %69 = llvm.getelementptr %59[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %68, %69 : f32, !llvm.ptr
            %70 = llvm.getelementptr %62[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %71 = llvm.load %70 : !llvm.ptr -> f32
            %72 = llvm.getelementptr %59[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %71, %72 : f32, !llvm.ptr
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf_rn(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
