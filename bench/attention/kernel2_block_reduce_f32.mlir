#map = affine_map<(d0)[s0] -> ((-d0 + s0 + 255) floordiv 256)>
#set = affine_set<(d0) : (d0 == 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_attention_kernel2_block_reduce_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i8 = arith.constant 0 : i8
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg5 : i32 to index
    %1 = arith.index_cast %arg4 : i32 to index
    %2 = llvm.mlir.undef : i32
    %3 = llvm.mlir.undef : f32
    affine.parallel (%arg6) = (0) to (symbol(%0)) {
      %alloca = memref.alloca() : memref<1x!llvm.struct<(struct<(array<11 x i32>)>)>>
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %cast = memref.cast %alloca : memref<1x!llvm.struct<(struct<(array<11 x i32>)>)>> to memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>
      affine.parallel (%arg7) = (0) to (256) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_0 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_1 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_2 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_3 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_4 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_5 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_6 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_7 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_8 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_9 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_10 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_11 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_12 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_13 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_14 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_15 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_16 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_17 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_18 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_19 = memref.alloca() : memref<1x!llvm.struct<(i8)>>
        %alloca_20 = memref.alloca() : memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>
        %alloca_21 = memref.alloca() : memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>
        %alloca_22 = memref.alloca() : memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>
        %alloca_23 = memref.alloca() : memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>
        %4 = arith.index_cast %arg7 : index to i32
        %5 = affine.for %arg8 = 0 to #map(%arg7)[%1] iter_args(%arg9 = %cst) -> (f32) {
          %40 = affine.load %arg1[%arg7 + %arg8 * 256] : memref<?xf32>
          %41 = func.call @__nv_fast_expf(%40) : (f32) -> f32
          %42 = affine.load %arg0[0] : memref<?xf32>
          %43 = arith.divf %41, %42 : f32
          %44 = affine.load %arg2[%arg6 + (%arg7 + %arg8 * 256) * symbol(%0)] : memref<?xf32>
          %45 = arith.mulf %43, %44 : f32
          %46 = arith.addf %arg9, %45 : f32
          affine.yield %46 : f32
        }
        %6 = "polygeist.memref2pointer"(%alloca_23) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>) -> !llvm.ptr
        llvm.store %cast, %6 : memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, !llvm.ptr
        %7 = llvm.getelementptr %6[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>
        llvm.store %4, %7 : i32, !llvm.ptr
        %8 = affine.load %alloca_23[0] : memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>
        affine.store %8, %alloca_22[0] : memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>
        %9 = "polygeist.memref2pointer"(%alloca_22) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>) -> !llvm.ptr
        %10 = llvm.load %9 : !llvm.ptr -> memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>
        %11 = "polygeist.memref2pointer"(%10) : (memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>) -> !llvm.ptr
        %12 = "polygeist.pointer2memref"(%11) : (!llvm.ptr) -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
        %13 = "polygeist.memref2pointer"(%alloca_21) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>) -> !llvm.ptr
        llvm.store %12, %13 : memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, !llvm.ptr
        %14 = llvm.getelementptr %13[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        llvm.store %4, %14 : i32, !llvm.ptr
        %15 = llvm.load %14 : !llvm.ptr -> i32
        %16 = arith.divsi %15, %c32_i32 : i32
        %17 = llvm.getelementptr %13[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        llvm.store %16, %17 : i32, !llvm.ptr
        %18 = llvm.getelementptr %13[0, 3] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        llvm.store %2, %18 : i32, !llvm.ptr
        %19 = affine.load %alloca_21[0] : memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>
        affine.store %19, %alloca_20[0] : memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>
        %20 = "polygeist.memref2pointer"(%alloca_19) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%20, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %21 = "polygeist.memref2pointer"(%alloca_18) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%21, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %22 = "polygeist.memref2pointer"(%alloca_17) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%22, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %23 = "polygeist.memref2pointer"(%alloca_16) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%23, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %24 = "polygeist.memref2pointer"(%alloca_15) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%24, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %25 = "polygeist.memref2pointer"(%alloca_14) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%25, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %26 = "polygeist.memref2pointer"(%alloca_13) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%26, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %27 = "polygeist.memref2pointer"(%alloca_12) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%27, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %28 = "polygeist.memref2pointer"(%alloca_11) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%28, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %29 = "polygeist.memref2pointer"(%alloca_10) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%29, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %30 = "polygeist.memref2pointer"(%alloca_9) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%30, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %31 = "polygeist.memref2pointer"(%alloca_8) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%31, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %32 = "polygeist.memref2pointer"(%alloca_20) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>) -> !llvm.ptr
        %33 = llvm.getelementptr %32[0, 3] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        %34 = llvm.load %33 : !llvm.ptr -> i32
        %35 = arith.cmpi eq, %34, %c0_i32 : i32
        scf.if %35 {
          %40 = llvm.load %32 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %41 = "polygeist.memref2pointer"(%40) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %42 = llvm.getelementptr %41[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %43 = llvm.getelementptr %32[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
          %44 = llvm.load %43 : !llvm.ptr -> i32
          %45 = llvm.getelementptr %42[%44] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %3, %45 : f32, !llvm.ptr
        }
        "polygeist.barrier"(%arg7, %c0, %c0) : (index, index, index) -> ()
        %36 = llvm.getelementptr %32[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        %37 = llvm.load %36 : !llvm.ptr -> i32
        %38 = arith.cmpi eq, %37, %c0_i32 : i32
        %39 = scf.if %38 -> (f32) {
          %40 = "polygeist.memref2pointer"(%alloca_7) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%40, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %41 = llvm.load %32 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %42 = "polygeist.memref2pointer"(%41) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %43 = llvm.getelementptr %42[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %44 = llvm.getelementptr %43[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %45 = llvm.load %44 : !llvm.ptr -> f32
          %46 = arith.addf %3, %45 : f32
          %47 = "polygeist.memref2pointer"(%alloca_6) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%47, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %48 = llvm.load %32 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %49 = "polygeist.memref2pointer"(%48) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %50 = llvm.getelementptr %49[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %51 = llvm.getelementptr %50[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %52 = llvm.load %51 : !llvm.ptr -> f32
          %53 = arith.addf %46, %52 : f32
          %54 = "polygeist.memref2pointer"(%alloca_5) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%54, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %55 = llvm.load %32 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %56 = "polygeist.memref2pointer"(%55) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %57 = llvm.getelementptr %56[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %58 = llvm.getelementptr %57[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %59 = llvm.load %58 : !llvm.ptr -> f32
          %60 = arith.addf %53, %59 : f32
          %61 = "polygeist.memref2pointer"(%alloca_4) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%61, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %62 = llvm.load %32 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %63 = "polygeist.memref2pointer"(%62) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %64 = llvm.getelementptr %63[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %65 = llvm.getelementptr %64[4] : (!llvm.ptr) -> !llvm.ptr, f32
          %66 = llvm.load %65 : !llvm.ptr -> f32
          %67 = arith.addf %60, %66 : f32
          %68 = "polygeist.memref2pointer"(%alloca_3) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%68, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %69 = llvm.load %32 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %70 = "polygeist.memref2pointer"(%69) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %71 = llvm.getelementptr %70[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %72 = llvm.getelementptr %71[5] : (!llvm.ptr) -> !llvm.ptr, f32
          %73 = llvm.load %72 : !llvm.ptr -> f32
          %74 = arith.addf %67, %73 : f32
          %75 = "polygeist.memref2pointer"(%alloca_2) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%75, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %76 = llvm.load %32 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %77 = "polygeist.memref2pointer"(%76) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %78 = llvm.getelementptr %77[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %79 = llvm.getelementptr %78[6] : (!llvm.ptr) -> !llvm.ptr, f32
          %80 = llvm.load %79 : !llvm.ptr -> f32
          %81 = arith.addf %74, %80 : f32
          %82 = "polygeist.memref2pointer"(%alloca_1) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%82, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %83 = llvm.load %32 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %84 = "polygeist.memref2pointer"(%83) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %85 = llvm.getelementptr %84[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %86 = llvm.getelementptr %85[7] : (!llvm.ptr) -> !llvm.ptr, f32
          %87 = llvm.load %86 : !llvm.ptr -> f32
          %88 = arith.addf %81, %87 : f32
          %89 = "polygeist.memref2pointer"(%alloca_0) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%89, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          scf.yield %88 : f32
        } else {
          scf.yield %3 : f32
        }
        affine.if #set(%arg7) {
          affine.store %39, %arg3[%arg6] : memref<?xf32>
        }
      }
    }
    return
  }
  func.func private @__nv_fast_expf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
