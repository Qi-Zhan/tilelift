// SPDX-License-Identifier: GPL-3.0-only
// Adapted from LeetCUDA by TileLift contributors (2026-05-18). See LICENSES/GPL-3.0.txt.
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c16_i32 = arith.constant 16 : i32
    %c4_i32 = arith.constant 4 : i32
    %c64_i32 = arith.constant 64 : i32
    %c15_i32 = arith.constant 15 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c4 = arith.constant 4 : index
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
    %6 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %7 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %8 = arith.addi %arg5, %c15_i32 : i32
    %9 = arith.divsi %8, %c16_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %alloca = memref.alloca() : memref<2x16x128xf32>
      %alloca_0 = memref.alloca() : memref<2x16x128xf32>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %12 = arith.index_cast %arg6 : index to i32
      %13 = arith.index_cast %arg7 : index to i32
      %14 = arith.muli %13, %c128_i32 : i32
      %15 = arith.muli %12, %c128_i32 : i32
      %16 = "polygeist.subindex"(%alloca_0, %c0) : (memref<2x16x128xf32>, index) -> memref<16x128xf32>
      %17 = "polygeist.subindex"(%alloca, %c1) : (memref<2x16x128xf32>, index) -> memref<16x128xf32>
      %18 = "polygeist.subindex"(%alloca_0, %c1) : (memref<2x16x128xf32>, index) -> memref<16x128xf32>
      %19 = arith.addi %14, %c64_i32 : i32
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 16) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x8xf32>
        %alloca_2 = memref.alloca() : memref<8xf32>
        %alloca_3 = memref.alloca() : memref<8xf32>
        %alloca_4 = memref.alloca() : memref<8xf32>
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
        %25 = arith.remsi %23, %c2_i32 : i32
        %26 = arith.cmpi eq, %25, %c0_i32 : i32
        %27 = arith.select %26, %c0_i32, %c8_i32 : i32
        %28 = arith.index_cast %27 : i32 to index
        %29 = arith.divsi %23, %c16_i32 : i32
        %30 = arith.remsi %23, %c16_i32 : i32
        %31 = arith.muli %30, %c8_i32 : i32
        %32 = arith.addi %14, %24 : i32
        %33 = arith.addi %15, %31 : i32
        %34 = arith.muli %32, %arg5 : i32
        %35 = arith.addi %34, %27 : i32
        %36 = arith.muli %29, %arg4 : i32
        %37 = arith.addi %36, %33 : i32
        %38 = arith.index_cast %29 : i32 to index
        %39 = "polygeist.subindex"(%16, %38) : (memref<16x128xf32>, index) -> memref<128xf32>
        %40 = "polygeist.memref2pointer"(%39) : (memref<128xf32>) -> !llvm.ptr
        affine.for %arg10 = 0 to 8 step 4 {
          %80 = arith.index_cast %arg10 : index to i32
          %81 = arith.addi %31, %80 : i32
          %82 = arith.index_cast %81 : i32 to index
          %83 = arith.muli %82, %c4 : index
          %84 = arith.index_cast %83 : index to i64
          %85 = llvm.getelementptr %40[%84] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %86 = arith.addi %37, %80 : i32
          %87 = arith.index_cast %86 : i32 to index
          %88 = arith.muli %87, %c4 : index
          %89 = arith.index_cast %88 : index to i64
          %90 = llvm.getelementptr %6[%89] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %91 = llvm.load %90 : !llvm.ptr -> f32
          llvm.store %91, %85 : f32, !llvm.ptr
          %92 = llvm.getelementptr %90[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %93 = llvm.load %92 : !llvm.ptr -> f32
          %94 = llvm.getelementptr %85[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %93, %94 : f32, !llvm.ptr
          %95 = llvm.getelementptr %90[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %96 = llvm.load %95 : !llvm.ptr -> f32
          %97 = llvm.getelementptr %85[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %96, %97 : f32, !llvm.ptr
          %98 = llvm.getelementptr %90[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %99 = llvm.load %98 : !llvm.ptr -> f32
          %100 = llvm.getelementptr %85[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %99, %100 : f32, !llvm.ptr
        }
        %41 = "polygeist.memref2pointer"(%alloca_4) : (memref<8xf32>) -> !llvm.ptr
        affine.for %arg10 = 0 to 8 step 4 {
          %80 = arith.index_cast %arg10 : index to i32
          %81 = arith.muli %arg10, %c4 : index
          %82 = arith.index_cast %81 : index to i64
          %83 = llvm.getelementptr %41[%82] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %84 = arith.addi %35, %80 : i32
          %85 = arith.index_cast %84 : i32 to index
          %86 = arith.muli %85, %c4 : index
          %87 = arith.index_cast %86 : index to i64
          %88 = llvm.getelementptr %7[%87] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %89 = llvm.load %88 : !llvm.ptr -> f32
          llvm.store %89, %83 : f32, !llvm.ptr
          %90 = llvm.getelementptr %88[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %91 = llvm.load %90 : !llvm.ptr -> f32
          %92 = llvm.getelementptr %83[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %91, %92 : f32, !llvm.ptr
          %93 = llvm.getelementptr %88[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %94 = llvm.load %93 : !llvm.ptr -> f32
          %95 = llvm.getelementptr %83[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %94, %95 : f32, !llvm.ptr
          %96 = llvm.getelementptr %88[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %97 = llvm.load %96 : !llvm.ptr -> f32
          %98 = llvm.getelementptr %83[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %97, %98 : f32, !llvm.ptr
        }
        %42 = arith.index_cast %24 : i32 to index
        affine.for %arg10 = 0 to 8 {
          %80 = affine.load %alloca_4[%arg10] : memref<8xf32>
          %81 = arith.addi %arg10, %28 : index
          memref.store %80, %alloca[%c0, %81, %42] : memref<2x16x128xf32>
        }
        "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        %43 = "polygeist.memref2pointer"(%alloca_3) : (memref<8xf32>) -> !llvm.ptr
        %44 = arith.muli %21, %c8_i32 : i32
        %45 = arith.divsi %44, %c2_i32 : i32
        %46 = arith.index_cast %45 : i32 to index
        %47 = arith.muli %46, %c4 : index
        %48 = arith.index_cast %47 : index to i64
        %49 = llvm.getelementptr %43[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %50 = arith.addi %45, %c64_i32 : i32
        %51 = arith.index_cast %50 : i32 to index
        %52 = arith.muli %51, %c4 : index
        %53 = arith.index_cast %52 : index to i64
        %54 = "polygeist.memref2pointer"(%alloca_2) : (memref<8xf32>) -> !llvm.ptr
        %55 = arith.muli %20, %c8_i32 : i32
        %56 = arith.divsi %55, %c2_i32 : i32
        %57 = arith.index_cast %56 : i32 to index
        %58 = arith.muli %57, %c4 : index
        %59 = arith.index_cast %58 : index to i64
        %60 = llvm.getelementptr %54[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %61 = arith.addi %56, %c64_i32 : i32
        %62 = arith.index_cast %61 : i32 to index
        %63 = arith.muli %62, %c4 : index
        %64 = arith.index_cast %63 : index to i64
        %65 = llvm.getelementptr %43[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %66 = llvm.getelementptr %43[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %67 = llvm.getelementptr %43[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %68 = llvm.getelementptr %49[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %69 = llvm.getelementptr %49[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %70 = llvm.getelementptr %49[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %71 = llvm.getelementptr %54[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %72 = llvm.getelementptr %54[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %73 = llvm.getelementptr %54[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %74 = llvm.getelementptr %60[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %75 = llvm.getelementptr %60[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %76 = llvm.getelementptr %60[3] : (!llvm.ptr) -> !llvm.ptr, f32
        affine.for %arg10 = 1 to %10 {
          %80 = arith.index_cast %arg10 : index to i32
          %81 = arith.addi %80, %c-1_i32 : i32
          %82 = arith.andi %81, %c1_i32 : i32
          %83 = arith.andi %80, %c1_i32 : i32
          %84 = arith.muli %80, %c16_i32 : i32
          %85 = arith.addi %84, %27 : i32
          %86 = arith.addi %34, %85 : i32
          %87 = arith.addi %84, %29 : i32
          %88 = arith.muli %87, %arg4 : i32
          %89 = arith.addi %88, %33 : i32
          %90 = arith.index_cast %83 : i32 to index
          %91 = "polygeist.subindex"(%alloca_0, %90) : (memref<2x16x128xf32>, index) -> memref<16x128xf32>
          %92 = "polygeist.subindex"(%91, %38) : (memref<16x128xf32>, index) -> memref<128xf32>
          %93 = "polygeist.memref2pointer"(%92) : (memref<128xf32>) -> !llvm.ptr
          affine.for %arg11 = 0 to 8 step 4 {
            %97 = arith.index_cast %arg11 : index to i32
            %98 = arith.addi %31, %97 : i32
            %99 = arith.index_cast %98 : i32 to index
            %100 = arith.muli %99, %c4 : index
            %101 = arith.index_cast %100 : index to i64
            %102 = llvm.getelementptr %93[%101] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %103 = arith.addi %89, %97 : i32
            %104 = arith.index_cast %103 : i32 to index
            %105 = arith.muli %104, %c4 : index
            %106 = arith.index_cast %105 : index to i64
            %107 = llvm.getelementptr %6[%106] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %108 = llvm.load %107 : !llvm.ptr -> f32
            llvm.store %108, %102 : f32, !llvm.ptr
            %109 = llvm.getelementptr %107[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %110 = llvm.load %109 : !llvm.ptr -> f32
            %111 = llvm.getelementptr %102[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %110, %111 : f32, !llvm.ptr
            %112 = llvm.getelementptr %107[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %113 = llvm.load %112 : !llvm.ptr -> f32
            %114 = llvm.getelementptr %102[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %113, %114 : f32, !llvm.ptr
            %115 = llvm.getelementptr %107[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %116 = llvm.load %115 : !llvm.ptr -> f32
            %117 = llvm.getelementptr %102[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %116, %117 : f32, !llvm.ptr
          }
          affine.for %arg11 = 0 to 8 step 4 {
            %97 = arith.index_cast %arg11 : index to i32
            %98 = arith.muli %arg11, %c4 : index
            %99 = arith.index_cast %98 : index to i64
            %100 = llvm.getelementptr %41[%99] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %101 = arith.addi %86, %97 : i32
            %102 = arith.index_cast %101 : i32 to index
            %103 = arith.muli %102, %c4 : index
            %104 = arith.index_cast %103 : index to i64
            %105 = llvm.getelementptr %7[%104] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %106 = llvm.load %105 : !llvm.ptr -> f32
            llvm.store %106, %100 : f32, !llvm.ptr
            %107 = llvm.getelementptr %105[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %108 = llvm.load %107 : !llvm.ptr -> f32
            %109 = llvm.getelementptr %100[1] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %108, %109 : f32, !llvm.ptr
            %110 = llvm.getelementptr %105[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %111 = llvm.load %110 : !llvm.ptr -> f32
            %112 = llvm.getelementptr %100[2] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %111, %112 : f32, !llvm.ptr
            %113 = llvm.getelementptr %105[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %114 = llvm.load %113 : !llvm.ptr -> f32
            %115 = llvm.getelementptr %100[3] : (!llvm.ptr) -> !llvm.ptr, f32
            llvm.store %114, %115 : f32, !llvm.ptr
          }
          %94 = arith.index_cast %82 : i32 to index
          %95 = "polygeist.subindex"(%alloca, %94) : (memref<2x16x128xf32>, index) -> memref<16x128xf32>
          %96 = "polygeist.subindex"(%alloca_0, %94) : (memref<2x16x128xf32>, index) -> memref<16x128xf32>
          affine.for %arg11 = 0 to 16 {
            %97 = "polygeist.subindex"(%95, %arg11) : (memref<16x128xf32>, index) -> memref<128xf32>
            %98 = "polygeist.memref2pointer"(%97) : (memref<128xf32>) -> !llvm.ptr
            %99 = llvm.getelementptr %98[%48] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %100 = llvm.load %99 : !llvm.ptr -> f32
            llvm.store %100, %43 : f32, !llvm.ptr
            %101 = llvm.getelementptr %99[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %102 = llvm.load %101 : !llvm.ptr -> f32
            llvm.store %102, %65 : f32, !llvm.ptr
            %103 = llvm.getelementptr %99[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %104 = llvm.load %103 : !llvm.ptr -> f32
            llvm.store %104, %66 : f32, !llvm.ptr
            %105 = llvm.getelementptr %99[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %106 = llvm.load %105 : !llvm.ptr -> f32
            llvm.store %106, %67 : f32, !llvm.ptr
            %107 = llvm.getelementptr %98[%53] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %108 = llvm.load %107 : !llvm.ptr -> f32
            llvm.store %108, %49 : f32, !llvm.ptr
            %109 = llvm.getelementptr %107[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %110 = llvm.load %109 : !llvm.ptr -> f32
            llvm.store %110, %68 : f32, !llvm.ptr
            %111 = llvm.getelementptr %107[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %112 = llvm.load %111 : !llvm.ptr -> f32
            llvm.store %112, %69 : f32, !llvm.ptr
            %113 = llvm.getelementptr %107[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %114 = llvm.load %113 : !llvm.ptr -> f32
            llvm.store %114, %70 : f32, !llvm.ptr
            %115 = "polygeist.subindex"(%96, %arg11) : (memref<16x128xf32>, index) -> memref<128xf32>
            %116 = "polygeist.memref2pointer"(%115) : (memref<128xf32>) -> !llvm.ptr
            %117 = llvm.getelementptr %116[%59] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %118 = llvm.load %117 : !llvm.ptr -> f32
            llvm.store %118, %54 : f32, !llvm.ptr
            %119 = llvm.getelementptr %117[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %120 = llvm.load %119 : !llvm.ptr -> f32
            llvm.store %120, %71 : f32, !llvm.ptr
            %121 = llvm.getelementptr %117[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %122 = llvm.load %121 : !llvm.ptr -> f32
            llvm.store %122, %72 : f32, !llvm.ptr
            %123 = llvm.getelementptr %117[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %124 = llvm.load %123 : !llvm.ptr -> f32
            llvm.store %124, %73 : f32, !llvm.ptr
            %125 = llvm.getelementptr %116[%64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %126 = llvm.load %125 : !llvm.ptr -> f32
            llvm.store %126, %60 : f32, !llvm.ptr
            %127 = llvm.getelementptr %125[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %128 = llvm.load %127 : !llvm.ptr -> f32
            llvm.store %128, %74 : f32, !llvm.ptr
            %129 = llvm.getelementptr %125[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %130 = llvm.load %129 : !llvm.ptr -> f32
            llvm.store %130, %75 : f32, !llvm.ptr
            %131 = llvm.getelementptr %125[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %132 = llvm.load %131 : !llvm.ptr -> f32
            llvm.store %132, %76 : f32, !llvm.ptr
            affine.for %arg12 = 0 to 8 {
              affine.for %arg13 = 0 to 8 {
                %133 = affine.load %alloca_3[%arg12] : memref<8xf32>
                %134 = affine.load %alloca_2[%arg13] : memref<8xf32>
                %135 = affine.load %alloca_1[%arg12, %arg13] : memref<8x8xf32>
                %136 = func.call @__nv_fmaf_rn(%133, %134, %135) : (f32, f32, f32) -> f32
                affine.store %136, %alloca_1[%arg12, %arg13] : memref<8x8xf32>
              }
            }
          }
          affine.for %arg11 = 0 to 8 {
            %97 = arith.index_cast %arg11 : index to i32
            %98 = arith.addi %27, %97 : i32
            %99 = arith.index_cast %98 : i32 to index
            %100 = affine.load %alloca_4[%arg11] : memref<8xf32>
            memref.store %100, %alloca[%90, %99, %42] : memref<2x16x128xf32>
          }
          "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        }
        affine.for %arg10 = 0 to 16 {
          %80 = "polygeist.subindex"(%17, %arg10) : (memref<16x128xf32>, index) -> memref<128xf32>
          %81 = "polygeist.memref2pointer"(%80) : (memref<128xf32>) -> !llvm.ptr
          %82 = llvm.getelementptr %81[%48] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %83 = llvm.load %82 : !llvm.ptr -> f32
          llvm.store %83, %43 : f32, !llvm.ptr
          %84 = llvm.getelementptr %82[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %85 = llvm.load %84 : !llvm.ptr -> f32
          llvm.store %85, %65 : f32, !llvm.ptr
          %86 = llvm.getelementptr %82[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %87 = llvm.load %86 : !llvm.ptr -> f32
          llvm.store %87, %66 : f32, !llvm.ptr
          %88 = llvm.getelementptr %82[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %89 = llvm.load %88 : !llvm.ptr -> f32
          llvm.store %89, %67 : f32, !llvm.ptr
          %90 = llvm.getelementptr %81[%53] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %91 = llvm.load %90 : !llvm.ptr -> f32
          llvm.store %91, %49 : f32, !llvm.ptr
          %92 = llvm.getelementptr %90[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %93 = llvm.load %92 : !llvm.ptr -> f32
          llvm.store %93, %68 : f32, !llvm.ptr
          %94 = llvm.getelementptr %90[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %95 = llvm.load %94 : !llvm.ptr -> f32
          llvm.store %95, %69 : f32, !llvm.ptr
          %96 = llvm.getelementptr %90[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %97 = llvm.load %96 : !llvm.ptr -> f32
          llvm.store %97, %70 : f32, !llvm.ptr
          %98 = "polygeist.subindex"(%18, %arg10) : (memref<16x128xf32>, index) -> memref<128xf32>
          %99 = "polygeist.memref2pointer"(%98) : (memref<128xf32>) -> !llvm.ptr
          %100 = llvm.getelementptr %99[%59] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %101 = llvm.load %100 : !llvm.ptr -> f32
          llvm.store %101, %54 : f32, !llvm.ptr
          %102 = llvm.getelementptr %100[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %103 = llvm.load %102 : !llvm.ptr -> f32
          llvm.store %103, %71 : f32, !llvm.ptr
          %104 = llvm.getelementptr %100[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %105 = llvm.load %104 : !llvm.ptr -> f32
          llvm.store %105, %72 : f32, !llvm.ptr
          %106 = llvm.getelementptr %100[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %107 = llvm.load %106 : !llvm.ptr -> f32
          llvm.store %107, %73 : f32, !llvm.ptr
          %108 = llvm.getelementptr %99[%64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %109 = llvm.load %108 : !llvm.ptr -> f32
          llvm.store %109, %60 : f32, !llvm.ptr
          %110 = llvm.getelementptr %108[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %111 = llvm.load %110 : !llvm.ptr -> f32
          llvm.store %111, %74 : f32, !llvm.ptr
          %112 = llvm.getelementptr %108[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %113 = llvm.load %112 : !llvm.ptr -> f32
          llvm.store %113, %75 : f32, !llvm.ptr
          %114 = llvm.getelementptr %108[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %115 = llvm.load %114 : !llvm.ptr -> f32
          llvm.store %115, %76 : f32, !llvm.ptr
          affine.for %arg11 = 0 to 8 {
            affine.for %arg12 = 0 to 8 {
              %116 = affine.load %alloca_3[%arg11] : memref<8xf32>
              %117 = affine.load %alloca_2[%arg12] : memref<8xf32>
              %118 = affine.load %alloca_1[%arg11, %arg12] : memref<8x8xf32>
              %119 = func.call @__nv_fmaf_rn(%116, %117, %118) : (f32, f32, f32) -> f32
              affine.store %119, %alloca_1[%arg11, %arg12] : memref<8x8xf32>
            }
          }
        }
        %77 = arith.addi %14, %45 : i32
        %78 = arith.addi %15, %56 : i32
        affine.for %arg10 = 0 to 4 {
          %80 = arith.index_cast %arg10 : index to i32
          %81 = arith.addi %77, %80 : i32
          %82 = arith.muli %81, %arg4 : i32
          %83 = arith.addi %82, %78 : i32
          %84 = arith.index_cast %83 : i32 to index
          %85 = arith.muli %84, %c4 : index
          %86 = arith.index_cast %85 : index to i64
          %87 = llvm.getelementptr %11[%86] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %88 = "polygeist.subindex"(%alloca_1, %arg10) : (memref<8x8xf32>, index) -> memref<8xf32>
          %89 = "polygeist.memref2pointer"(%88) : (memref<8xf32>) -> !llvm.ptr
          %90 = llvm.load %89 : !llvm.ptr -> f32
          llvm.store %90, %87 : f32, !llvm.ptr
          %91 = llvm.getelementptr %89[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %92 = llvm.load %91 : !llvm.ptr -> f32
          %93 = llvm.getelementptr %87[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %92, %93 : f32, !llvm.ptr
          %94 = llvm.getelementptr %89[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %95 = llvm.load %94 : !llvm.ptr -> f32
          %96 = llvm.getelementptr %87[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %95, %96 : f32, !llvm.ptr
          %97 = llvm.getelementptr %89[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %98 = llvm.load %97 : !llvm.ptr -> f32
          %99 = llvm.getelementptr %87[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %98, %99 : f32, !llvm.ptr
          %100 = arith.addi %83, %c64_i32 : i32
          %101 = arith.index_cast %100 : i32 to index
          %102 = arith.muli %101, %c4 : index
          %103 = arith.index_cast %102 : index to i64
          %104 = llvm.getelementptr %11[%103] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %105 = llvm.getelementptr %89[16] : (!llvm.ptr) -> !llvm.ptr, i8
          %106 = llvm.load %105 : !llvm.ptr -> f32
          llvm.store %106, %104 : f32, !llvm.ptr
          %107 = llvm.getelementptr %105[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %108 = llvm.load %107 : !llvm.ptr -> f32
          %109 = llvm.getelementptr %104[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %108, %109 : f32, !llvm.ptr
          %110 = llvm.getelementptr %105[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %111 = llvm.load %110 : !llvm.ptr -> f32
          %112 = llvm.getelementptr %104[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %111, %112 : f32, !llvm.ptr
          %113 = llvm.getelementptr %105[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %114 = llvm.load %113 : !llvm.ptr -> f32
          %115 = llvm.getelementptr %104[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %114, %115 : f32, !llvm.ptr
        }
        %79 = arith.addi %19, %45 : i32
        affine.for %arg10 = 0 to 4 {
          %80 = arith.index_cast %arg10 : index to i32
          %81 = arith.addi %79, %80 : i32
          %82 = arith.muli %81, %arg4 : i32
          %83 = arith.addi %82, %78 : i32
          %84 = arith.index_cast %83 : i32 to index
          %85 = arith.muli %84, %c4 : index
          %86 = arith.index_cast %85 : index to i64
          %87 = llvm.getelementptr %11[%86] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %88 = arith.addi %80, %c4_i32 : i32
          %89 = arith.index_cast %88 : i32 to index
          %90 = "polygeist.subindex"(%alloca_1, %89) : (memref<8x8xf32>, index) -> memref<8xf32>
          %91 = "polygeist.memref2pointer"(%90) : (memref<8xf32>) -> !llvm.ptr
          %92 = llvm.load %91 : !llvm.ptr -> f32
          llvm.store %92, %87 : f32, !llvm.ptr
          %93 = llvm.getelementptr %91[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %94 = llvm.load %93 : !llvm.ptr -> f32
          %95 = llvm.getelementptr %87[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %94, %95 : f32, !llvm.ptr
          %96 = llvm.getelementptr %91[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %97 = llvm.load %96 : !llvm.ptr -> f32
          %98 = llvm.getelementptr %87[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %97, %98 : f32, !llvm.ptr
          %99 = llvm.getelementptr %91[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %100 = llvm.load %99 : !llvm.ptr -> f32
          %101 = llvm.getelementptr %87[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %100, %101 : f32, !llvm.ptr
          %102 = arith.addi %83, %c64_i32 : i32
          %103 = arith.index_cast %102 : i32 to index
          %104 = arith.muli %103, %c4 : index
          %105 = arith.index_cast %104 : index to i64
          %106 = llvm.getelementptr %11[%105] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %107 = llvm.getelementptr %91[16] : (!llvm.ptr) -> !llvm.ptr, i8
          %108 = llvm.load %107 : !llvm.ptr -> f32
          llvm.store %108, %106 : f32, !llvm.ptr
          %109 = llvm.getelementptr %107[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %110 = llvm.load %109 : !llvm.ptr -> f32
          %111 = llvm.getelementptr %106[1] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %110, %111 : f32, !llvm.ptr
          %112 = llvm.getelementptr %107[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %113 = llvm.load %112 : !llvm.ptr -> f32
          %114 = llvm.getelementptr %106[2] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %113, %114 : f32, !llvm.ptr
          %115 = llvm.getelementptr %107[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %116 = llvm.load %115 : !llvm.ptr -> f32
          %117 = llvm.getelementptr %106[3] : (!llvm.ptr) -> !llvm.ptr, f32
          llvm.store %116, %117 : f32, !llvm.ptr
        }
      }
    }
    return
  }
  func.func private @__nv_fmaf_rn(f32, f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
