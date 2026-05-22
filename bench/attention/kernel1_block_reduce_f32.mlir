#set = affine_set<(d0) : (d0 == 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_attention_kernel1_block_reduce_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i8 = arith.constant 0 : i8
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg4 : i32 to index
    %1 = llvm.mlir.undef : i32
    %2 = llvm.mlir.undef : f32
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
        %3 = arith.index_cast %arg7 : index to i32
        %4 = "polygeist.memref2pointer"(%alloca_23) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>) -> !llvm.ptr
        llvm.store %cast, %4 : memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, !llvm.ptr
        %5 = llvm.getelementptr %4[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>
        llvm.store %3, %5 : i32, !llvm.ptr
        %6 = affine.load %alloca_23[0] : memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>
        affine.store %6, %alloca_22[0] : memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>
        %7 = "polygeist.memref2pointer"(%alloca_22) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>, i32)>>) -> !llvm.ptr
        %8 = llvm.load %7 : !llvm.ptr -> memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>
        %9 = "polygeist.memref2pointer"(%8) : (memref<?x!llvm.struct<(struct<(array<11 x i32>)>)>>) -> !llvm.ptr
        %10 = "polygeist.pointer2memref"(%9) : (!llvm.ptr) -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
        %11 = "polygeist.memref2pointer"(%alloca_21) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>) -> !llvm.ptr
        llvm.store %10, %11 : memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, !llvm.ptr
        %12 = llvm.getelementptr %11[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        llvm.store %3, %12 : i32, !llvm.ptr
        %13 = llvm.load %12 : !llvm.ptr -> i32
        %14 = arith.divsi %13, %c32_i32 : i32
        %15 = llvm.getelementptr %11[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        llvm.store %14, %15 : i32, !llvm.ptr
        %16 = llvm.getelementptr %11[0, 3] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        llvm.store %1, %16 : i32, !llvm.ptr
        %17 = affine.load %alloca_21[0] : memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>
        affine.store %17, %alloca_20[0] : memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>
        %18 = "polygeist.memref2pointer"(%alloca_19) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%18, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %19 = "polygeist.memref2pointer"(%alloca_18) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%19, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %20 = "polygeist.memref2pointer"(%alloca_17) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%20, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %21 = "polygeist.memref2pointer"(%alloca_16) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%21, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %22 = "polygeist.memref2pointer"(%alloca_15) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%22, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %23 = "polygeist.memref2pointer"(%alloca_14) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%23, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %24 = "polygeist.memref2pointer"(%alloca_13) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%24, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %25 = "polygeist.memref2pointer"(%alloca_12) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%25, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %26 = "polygeist.memref2pointer"(%alloca_11) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%26, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %27 = "polygeist.memref2pointer"(%alloca_10) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%27, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %28 = "polygeist.memref2pointer"(%alloca_9) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%28, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %29 = "polygeist.memref2pointer"(%alloca_8) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
        "llvm.intr.memset"(%29, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
        %30 = "polygeist.memref2pointer"(%alloca_20) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>) -> !llvm.ptr
        %31 = llvm.getelementptr %30[0, 3] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        %32 = llvm.load %31 : !llvm.ptr -> i32
        %33 = arith.cmpi eq, %32, %c0_i32 : i32
        scf.if %33 {
          %38 = llvm.load %30 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %39 = "polygeist.memref2pointer"(%38) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %40 = llvm.getelementptr %39[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %41 = llvm.getelementptr %30[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
          %42 = llvm.load %41 : !llvm.ptr -> i32
          %43 = llvm.getelementptr %40[%42] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %2, %43 : f32, !llvm.ptr
        }
        "polygeist.barrier"(%arg7, %c0, %c0) : (index, index, index) -> ()
        %34 = llvm.getelementptr %30[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>
        %35 = llvm.load %34 : !llvm.ptr -> i32
        %36 = arith.cmpi eq, %35, %c0_i32 : i32
        %37 = scf.if %36 -> (f32) {
          %38 = "polygeist.memref2pointer"(%alloca_7) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%38, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %39 = llvm.load %30 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %40 = "polygeist.memref2pointer"(%39) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %41 = llvm.getelementptr %40[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %42 = llvm.getelementptr %41[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %43 = llvm.load %42 : !llvm.ptr -> f32
          %44 = arith.addf %2, %43 : f32
          %45 = "polygeist.memref2pointer"(%alloca_6) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%45, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %46 = llvm.load %30 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %47 = "polygeist.memref2pointer"(%46) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %48 = llvm.getelementptr %47[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %49 = llvm.getelementptr %48[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %50 = llvm.load %49 : !llvm.ptr -> f32
          %51 = arith.addf %44, %50 : f32
          %52 = "polygeist.memref2pointer"(%alloca_5) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%52, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %53 = llvm.load %30 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %54 = "polygeist.memref2pointer"(%53) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %55 = llvm.getelementptr %54[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %56 = llvm.getelementptr %55[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %57 = llvm.load %56 : !llvm.ptr -> f32
          %58 = arith.addf %51, %57 : f32
          %59 = "polygeist.memref2pointer"(%alloca_4) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%59, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %60 = llvm.load %30 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %61 = "polygeist.memref2pointer"(%60) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %62 = llvm.getelementptr %61[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %63 = llvm.getelementptr %62[4] : (!llvm.ptr) -> !llvm.ptr, f32
          %64 = llvm.load %63 : !llvm.ptr -> f32
          %65 = arith.addf %58, %64 : f32
          %66 = "polygeist.memref2pointer"(%alloca_3) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%66, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %67 = llvm.load %30 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %68 = "polygeist.memref2pointer"(%67) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %69 = llvm.getelementptr %68[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %70 = llvm.getelementptr %69[5] : (!llvm.ptr) -> !llvm.ptr, f32
          %71 = llvm.load %70 : !llvm.ptr -> f32
          %72 = arith.addf %65, %71 : f32
          %73 = "polygeist.memref2pointer"(%alloca_2) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%73, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %74 = llvm.load %30 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %75 = "polygeist.memref2pointer"(%74) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %76 = llvm.getelementptr %75[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %77 = llvm.getelementptr %76[6] : (!llvm.ptr) -> !llvm.ptr, f32
          %78 = llvm.load %77 : !llvm.ptr -> f32
          %79 = arith.addf %72, %78 : f32
          %80 = "polygeist.memref2pointer"(%alloca_1) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%80, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          %81 = llvm.load %30 : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
          %82 = "polygeist.memref2pointer"(%81) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
          %83 = llvm.getelementptr %82[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
          %84 = llvm.getelementptr %83[7] : (!llvm.ptr) -> !llvm.ptr, f32
          %85 = llvm.load %84 : !llvm.ptr -> f32
          %86 = arith.addf %79, %85 : f32
          %87 = "polygeist.memref2pointer"(%alloca_0) : (memref<1x!llvm.struct<(i8)>>) -> !llvm.ptr
          "llvm.intr.memset"(%87, %c0_i8, %c1_i64) <{isVolatile = true}> : (!llvm.ptr, i8, i64) -> ()
          scf.yield %86 : f32
        } else {
          scf.yield %2 : f32
        }
        affine.if #set(%arg7) {
          affine.store %37, %arg2[%arg6] : memref<?xf32>
          %38 = func.call @__nv_fast_expf(%37) : (f32) -> f32
          %39 = memref.atomic_rmw addf %38, %arg3[%c0] : (f32, memref<?xf32>) -> f32
        }
      }
    }
    return
  }
  func.func private @__nv_fast_expf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
