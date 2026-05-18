#map = affine_map<(d0)[s0] -> ((d0 * -4 + s0 + 1023) floordiv 1024)>
#set = affine_set<(d0) : (d0 mod 32 == 0)>
#set1 = affine_set<(d0) : (d0 floordiv 32 == 0)>
#set2 = affine_set<(d0) : (-d0 + (d0 floordiv 32) * 32 + 7 >= 0)>
#set3 = affine_set<(d0) : (d0 == 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_layernorm_forward0_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %arg6: i32, %arg7: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1024 = arith.constant 1024 : index
    %c31_i32 = arith.constant 31 : i32
    %c32 = arith.constant 32 : index
    %c1_i32 = arith.constant 1 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c16_i32 = arith.constant 16 : i32
    %c32_i32 = arith.constant 32 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant 9.99999974E-6 : f32
    %c128_i32 = arith.constant 128 : i32
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg6 : i32 to index
    %1 = arith.index_cast %arg7 : i32 to index
    %2 = "polygeist.memref2pointer"(%arg3) : (memref<?xf32>) -> !llvm.ptr
    %3 = arith.sitofp %arg7 : i32 to f32
    %4 = llvm.mlir.zero : !llvm.ptr
    %5 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    %6 = llvm.icmp "ne" %5, %4 : !llvm.ptr
    %7 = "polygeist.memref2pointer"(%arg4) : (memref<?xf32>) -> !llvm.ptr
    %8 = "polygeist.memref2pointer"(%arg5) : (memref<?xf32>) -> !llvm.ptr
    %9 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg8) = (0) to (symbol(%0)) {
      %alloca = memref.alloca() : memref<32xf32>
      %alloca_1 = memref.alloca() : memref<32xf32>
      "polygeist.noop"(%arg8, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %10 = arith.index_cast %arg8 : index to i32
      %11 = arith.muli %10, %arg7 : i32
      %12 = arith.index_cast %11 : i32 to index
      affine.parallel (%arg9) = (0) to (256) {
        "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_2 = memref.alloca() : memref<f32>
        %alloca_3 = memref.alloca() : memref<f32>
        %alloca_4 = memref.alloca() : memref<f32>
        %alloca_5 = memref.alloca() : memref<f32>
        %alloca_6 = memref.alloca() : memref<4xf32>
        %alloca_7 = memref.alloca() : memref<4xf32>
        %alloca_8 = memref.alloca() : memref<4xf32>
        %alloca_9 = memref.alloca() : memref<f32>
        %alloca_10 = memref.alloca() : memref<4xf32>
        %13 = arith.index_cast %arg9 : index to i32
        %14 = arith.divui %13, %c32_i32 : i32
        %15 = arith.remui %13, %c32_i32 : i32
        %16 = arith.muli %14, %c128_i32 : i32
        %17 = arith.muli %15, %c4_i32 : i32
        %18 = arith.addi %16, %17 : i32
        affine.store %cst, %alloca_9[] : memref<f32>
        %19 = arith.index_cast %18 : i32 to index
        %20 = "polygeist.memref2pointer"(%alloca_10) : (memref<4xf32>) -> !llvm.ptr
        %21 = llvm.getelementptr %20[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %22 = llvm.getelementptr %20[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %23 = llvm.getelementptr %20[3] : (!llvm.ptr) -> !llvm.ptr, i32
        affine.for %arg10 = 0 to #map(%arg9)[%1] {
          %54 = arith.muli %arg10, %c1024 : index
          %55 = arith.addi %19, %54 : index
          %56 = arith.addi %55, %12 : index
          %57 = arith.muli %56, %c4 : index
          %58 = arith.index_cast %57 : index to i64
          %59 = llvm.getelementptr %2[%58] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %60 = llvm.load %59 : !llvm.ptr -> i32
          llvm.store %60, %20 : i32, !llvm.ptr
          %61 = llvm.getelementptr %59[1] : (!llvm.ptr) -> !llvm.ptr, i32
          %62 = llvm.load %61 : !llvm.ptr -> i32
          llvm.store %62, %21 : i32, !llvm.ptr
          %63 = llvm.getelementptr %59[2] : (!llvm.ptr) -> !llvm.ptr, i32
          %64 = llvm.load %63 : !llvm.ptr -> i32
          llvm.store %64, %22 : i32, !llvm.ptr
          %65 = llvm.getelementptr %59[3] : (!llvm.ptr) -> !llvm.ptr, i32
          %66 = llvm.load %65 : !llvm.ptr -> i32
          llvm.store %66, %23 : i32, !llvm.ptr
          affine.for %arg11 = 0 to 4 {
            %67 = affine.load %alloca_10[%arg11] : memref<4xf32>
            %68 = affine.load %alloca_9[] : memref<f32>
            %69 = arith.addf %68, %67 : f32
            affine.store %69, %alloca_9[] : memref<f32>
          }
        }
        %24 = arith.remsi %arg9, %c32 : index
        %25 = arith.addi %24, %c32 : index
        %26 = arith.cmpi slt, %24, %c0 : index
        %27 = arith.select %26, %25, %24 : index
        %28 = affine.load %alloca_9[] : memref<f32>
        %29 = arith.addf %28, %cst : f32
        affine.store %29, %alloca_4[] : memref<f32>
        %30:2 = scf.while (%arg10 = %c16_i32, %arg11 = %29) : (i32, f32) -> (f32, i32) {
          %54 = arith.cmpi sgt, %arg10, %c0_i32 : i32
          scf.condition(%54) %arg11, %arg10 : f32, i32
        } do {
        ^bb0(%arg10: f32, %arg11: i32):
          %54 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg10, %arg11, %c31_i32) : (i32, f32, i32, i32) -> f32
          %55 = affine.load %alloca_4[] : memref<f32>
          %56 = arith.addf %54, %55 : f32
          affine.store %56, %alloca_4[] : memref<f32>
          %57 = arith.shrsi %arg11, %c1_i32 : i32
          scf.yield %57, %56 : i32, f32
        }
        affine.if #set(%arg9) {
          affine.store %30#0, %alloca_1[%arg9 floordiv 32] : memref<32xf32>
        }
        "polygeist.barrier"(%arg9, %c0, %c0) : (index, index, index) -> ()
        affine.if #set1(%arg9) {
          %54 = affine.if #set2(%arg9) -> f32 {
            %56 = memref.load %alloca_1[%27] : memref<32xf32>
            affine.yield %56 : f32
          } else {
            affine.yield %cst : f32
          }
          affine.store %54, %alloca_5[] : memref<f32>
          %55:2 = scf.while (%arg10 = %c16_i32, %arg11 = %54) : (i32, f32) -> (f32, i32) {
            %56 = arith.cmpi sgt, %arg10, %c0_i32 : i32
            scf.condition(%56) %arg11, %arg10 : f32, i32
          } do {
          ^bb0(%arg10: f32, %arg11: i32):
            %56 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg10, %arg11, %c31_i32) : (i32, f32, i32, i32) -> f32
            %57 = affine.load %alloca_5[] : memref<f32>
            %58 = arith.addf %56, %57 : f32
            affine.store %58, %alloca_5[] : memref<f32>
            %59 = arith.shrsi %arg11, %c1_i32 : i32
            scf.yield %59, %58 : i32, f32
          }
          affine.if #set(%arg9) {
            affine.store %55#0, %alloca_1[0] : memref<32xf32>
          }
        }
        "polygeist.barrier"(%arg9, %c0, %c0) : (index, index, index) -> ()
        %31 = affine.load %alloca_1[0] : memref<32xf32>
        %32 = arith.divf %31, %3 : f32
        %33 = arith.cmpi eq, %13, %c0_i32 : i32
        affine.if #set3(%arg9) {
          affine.store %32, %arg1[%arg8] : memref<?xf32>
        }
        affine.store %cst, %alloca_9[] : memref<f32>
        affine.for %arg10 = 0 to #map(%arg9)[%1] {
          %54 = arith.muli %arg10, %c1024 : index
          %55 = arith.addi %19, %54 : index
          %56 = arith.addi %55, %12 : index
          %57 = arith.muli %56, %c4 : index
          %58 = arith.index_cast %57 : index to i64
          %59 = llvm.getelementptr %2[%58] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %60 = llvm.load %59 : !llvm.ptr -> i32
          llvm.store %60, %20 : i32, !llvm.ptr
          %61 = llvm.getelementptr %59[1] : (!llvm.ptr) -> !llvm.ptr, i32
          %62 = llvm.load %61 : !llvm.ptr -> i32
          llvm.store %62, %21 : i32, !llvm.ptr
          %63 = llvm.getelementptr %59[2] : (!llvm.ptr) -> !llvm.ptr, i32
          %64 = llvm.load %63 : !llvm.ptr -> i32
          llvm.store %64, %22 : i32, !llvm.ptr
          %65 = llvm.getelementptr %59[3] : (!llvm.ptr) -> !llvm.ptr, i32
          %66 = llvm.load %65 : !llvm.ptr -> i32
          llvm.store %66, %23 : i32, !llvm.ptr
          affine.for %arg11 = 0 to 4 {
            %67 = affine.load %alloca_10[%arg11] : memref<4xf32>
            %68 = arith.subf %67, %32 : f32
            %69 = arith.mulf %68, %68 : f32
            %70 = affine.load %alloca_9[] : memref<f32>
            %71 = arith.addf %70, %69 : f32
            affine.store %71, %alloca_9[] : memref<f32>
          }
        }
        %34 = affine.load %alloca_9[] : memref<f32>
        %35 = arith.addf %34, %cst : f32
        affine.store %35, %alloca_2[] : memref<f32>
        %36:2 = scf.while (%arg10 = %c16_i32, %arg11 = %35) : (i32, f32) -> (f32, i32) {
          %54 = arith.cmpi sgt, %arg10, %c0_i32 : i32
          scf.condition(%54) %arg11, %arg10 : f32, i32
        } do {
        ^bb0(%arg10: f32, %arg11: i32):
          %54 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg10, %arg11, %c31_i32) : (i32, f32, i32, i32) -> f32
          %55 = affine.load %alloca_2[] : memref<f32>
          %56 = arith.addf %54, %55 : f32
          affine.store %56, %alloca_2[] : memref<f32>
          %57 = arith.shrsi %arg11, %c1_i32 : i32
          scf.yield %57, %56 : i32, f32
        }
        affine.if #set(%arg9) {
          affine.store %36#0, %alloca[%arg9 floordiv 32] : memref<32xf32>
        }
        "polygeist.barrier"(%arg9, %c0, %c0) : (index, index, index) -> ()
        affine.if #set1(%arg9) {
          %54 = affine.if #set2(%arg9) -> f32 {
            %56 = memref.load %alloca[%27] : memref<32xf32>
            affine.yield %56 : f32
          } else {
            affine.yield %cst : f32
          }
          affine.store %54, %alloca_3[] : memref<f32>
          %55:2 = scf.while (%arg10 = %c16_i32, %arg11 = %54) : (i32, f32) -> (f32, i32) {
            %56 = arith.cmpi sgt, %arg10, %c0_i32 : i32
            scf.condition(%56) %arg11, %arg10 : f32, i32
          } do {
          ^bb0(%arg10: f32, %arg11: i32):
            %56 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg10, %arg11, %c31_i32) : (i32, f32, i32, i32) -> f32
            %57 = affine.load %alloca_3[] : memref<f32>
            %58 = arith.addf %56, %57 : f32
            affine.store %58, %alloca_3[] : memref<f32>
            %59 = arith.shrsi %arg11, %c1_i32 : i32
            scf.yield %59, %58 : i32, f32
          }
          affine.if #set(%arg9) {
            affine.store %55#0, %alloca[0] : memref<32xf32>
          }
        }
        "polygeist.barrier"(%arg9, %c0, %c0) : (index, index, index) -> ()
        %37 = affine.load %alloca[0] : memref<32xf32>
        %38 = arith.divf %37, %3 : f32
        %39 = arith.addf %38, %cst_0 : f32
        %40 = func.call @__nv_rsqrtf(%39) : (f32) -> f32
        %41 = arith.andi %33, %6 : i1
        scf.if %41 {
          affine.store %40, %arg2[%arg8] : memref<?xf32>
        }
        %42 = "polygeist.memref2pointer"(%alloca_7) : (memref<4xf32>) -> !llvm.ptr
        %43 = llvm.getelementptr %42[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %44 = llvm.getelementptr %42[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %45 = llvm.getelementptr %42[3] : (!llvm.ptr) -> !llvm.ptr, i32
        %46 = "polygeist.memref2pointer"(%alloca_6) : (memref<4xf32>) -> !llvm.ptr
        %47 = llvm.getelementptr %46[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %48 = llvm.getelementptr %46[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %49 = llvm.getelementptr %46[3] : (!llvm.ptr) -> !llvm.ptr, i32
        %50 = "polygeist.memref2pointer"(%alloca_8) : (memref<4xf32>) -> !llvm.ptr
        %51 = llvm.getelementptr %50[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %52 = llvm.getelementptr %50[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %53 = llvm.getelementptr %50[3] : (!llvm.ptr) -> !llvm.ptr, i32
        affine.for %arg10 = 0 to #map(%arg9)[%1] {
          %54 = arith.muli %arg10, %c1024 : index
          %55 = arith.addi %19, %54 : index
          %56 = arith.addi %55, %12 : index
          %57 = arith.muli %56, %c4 : index
          %58 = arith.index_cast %57 : index to i64
          %59 = llvm.getelementptr %2[%58] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %60 = llvm.load %59 : !llvm.ptr -> i32
          llvm.store %60, %20 : i32, !llvm.ptr
          %61 = llvm.getelementptr %59[1] : (!llvm.ptr) -> !llvm.ptr, i32
          %62 = llvm.load %61 : !llvm.ptr -> i32
          llvm.store %62, %21 : i32, !llvm.ptr
          %63 = llvm.getelementptr %59[2] : (!llvm.ptr) -> !llvm.ptr, i32
          %64 = llvm.load %63 : !llvm.ptr -> i32
          llvm.store %64, %22 : i32, !llvm.ptr
          %65 = llvm.getelementptr %59[3] : (!llvm.ptr) -> !llvm.ptr, i32
          %66 = llvm.load %65 : !llvm.ptr -> i32
          llvm.store %66, %23 : i32, !llvm.ptr
          %67 = arith.muli %55, %c4 : index
          %68 = arith.index_cast %67 : index to i64
          %69 = llvm.getelementptr %7[%68] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %70 = llvm.load %69 : !llvm.ptr -> i32
          llvm.store %70, %42 : i32, !llvm.ptr
          %71 = llvm.getelementptr %69[1] : (!llvm.ptr) -> !llvm.ptr, i32
          %72 = llvm.load %71 : !llvm.ptr -> i32
          llvm.store %72, %43 : i32, !llvm.ptr
          %73 = llvm.getelementptr %69[2] : (!llvm.ptr) -> !llvm.ptr, i32
          %74 = llvm.load %73 : !llvm.ptr -> i32
          llvm.store %74, %44 : i32, !llvm.ptr
          %75 = llvm.getelementptr %69[3] : (!llvm.ptr) -> !llvm.ptr, i32
          %76 = llvm.load %75 : !llvm.ptr -> i32
          llvm.store %76, %45 : i32, !llvm.ptr
          %77 = llvm.getelementptr %8[%68] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %78 = llvm.load %77 : !llvm.ptr -> i32
          llvm.store %78, %46 : i32, !llvm.ptr
          %79 = llvm.getelementptr %77[1] : (!llvm.ptr) -> !llvm.ptr, i32
          %80 = llvm.load %79 : !llvm.ptr -> i32
          llvm.store %80, %47 : i32, !llvm.ptr
          %81 = llvm.getelementptr %77[2] : (!llvm.ptr) -> !llvm.ptr, i32
          %82 = llvm.load %81 : !llvm.ptr -> i32
          llvm.store %82, %48 : i32, !llvm.ptr
          %83 = llvm.getelementptr %77[3] : (!llvm.ptr) -> !llvm.ptr, i32
          %84 = llvm.load %83 : !llvm.ptr -> i32
          llvm.store %84, %49 : i32, !llvm.ptr
          affine.for %arg11 = 0 to 4 {
            %93 = affine.load %alloca_10[%arg11] : memref<4xf32>
            %94 = arith.subf %93, %32 : f32
            %95 = arith.mulf %94, %40 : f32
            %96 = affine.load %alloca_7[%arg11] : memref<4xf32>
            %97 = arith.mulf %95, %96 : f32
            %98 = affine.load %alloca_6[%arg11] : memref<4xf32>
            %99 = arith.addf %97, %98 : f32
            affine.store %99, %alloca_8[%arg11] : memref<4xf32>
          }
          %85 = llvm.getelementptr %9[%58] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %86 = llvm.load %50 : !llvm.ptr -> i32
          llvm.store %86, %85 : i32, !llvm.ptr
          %87 = llvm.load %51 : !llvm.ptr -> i32
          %88 = llvm.getelementptr %85[1] : (!llvm.ptr) -> !llvm.ptr, i32
          llvm.store %87, %88 : i32, !llvm.ptr
          %89 = llvm.load %52 : !llvm.ptr -> i32
          %90 = llvm.getelementptr %85[2] : (!llvm.ptr) -> !llvm.ptr, i32
          llvm.store %89, %90 : i32, !llvm.ptr
          %91 = llvm.load %53 : !llvm.ptr -> i32
          %92 = llvm.getelementptr %85[3] : (!llvm.ptr) -> !llvm.ptr, i32
          llvm.store %91, %92 : i32, !llvm.ptr
        }
      }
    }
    return
  }
  func.func private @__nv_rsqrtf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
