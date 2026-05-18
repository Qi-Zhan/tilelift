#map = affine_map<(d0)[s0] -> ((-d0 + s0 + 1023) floordiv 1024)>
#set = affine_set<(d0) : (-d0 + (d0 floordiv 32) * 32 + 31 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  llvm.mlir.global linkonce_odr @_ZN18cooperative_groups4__v17details4tile13_tile_helpersILj1ELj4294967295ELj31ELj5EE8laneMaskE() {addr_space = 0 : i32} : i32 {
    %c31_i32 = arith.constant 31 : i32
    llvm.return %c31_i32 : i32
  }
  func.func @launch_hecbench_master_groupnorm_forward_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 9.99999974E-6 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c32 = arith.constant 32 : index
    %c-1 = arith.constant -1 : index
    %c16_i32 = arith.constant 16 : i32
    %c1_i32 = arith.constant 1 : i32
    %c31_i32 = arith.constant 31 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %0 = arith.muli %arg6, %arg10 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg8 : i32 to index
    %3 = arith.muli %arg8, %arg9 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.sitofp %3 : i32 to f32
    %6 = llvm.mlir.zero : !llvm.ptr
    %7 = "polygeist.memref2pointer"(%arg4) : (memref<?xf32>) -> !llvm.ptr
    %8 = llvm.icmp "ne" %7, %6 : !llvm.ptr
    %9 = "polygeist.memref2pointer"(%arg5) : (memref<?xf32>) -> !llvm.ptr
    %10 = llvm.icmp "ne" %9, %6 : !llvm.ptr
    affine.parallel (%arg11) = (0) to (symbol(%1)) {
      %alloca = memref.alloca() : memref<32xf32>
      %alloca_1 = memref.alloca() : memref<32xf32>
      "polygeist.noop"(%arg11, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %11 = arith.index_cast %arg11 : index to i32
      %12 = arith.remui %11, %arg10 : i32
      %13 = arith.muli %12, %arg9 : i32
      %14 = arith.index_cast %13 : i32 to index
      affine.parallel (%arg12) = (0) to (1024) {
        "polygeist.noop"(%arg12, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_2 = memref.alloca() : memref<f32>
        %alloca_3 = memref.alloca() : memref<f32>
        %alloca_4 = memref.alloca() : memref<1x!llvm.struct<(struct<(struct<(struct<(struct<(ptr)>, array<8 x i8>)>)>)>)>>
        %alloca_5 = memref.alloca() : memref<f32>
        %alloca_6 = memref.alloca() : memref<f32>
        %alloca_7 = memref.alloca() : memref<f32>
        %alloca_8 = memref.alloca() : memref<f32>
        %15 = "polygeist.memref2pointer"(%alloca_4) : (memref<1x!llvm.struct<(struct<(struct<(struct<(struct<(ptr)>, array<8 x i8>)>)>)>)>>) -> !llvm.ptr
        %16 = llvm.getelementptr %15[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, i32, i32)>
        llvm.store %c4_i32, %16 : i32, !llvm.ptr
        llvm.store %c0_i32, %15 : i32, !llvm.ptr
        %17 = arith.remsi %arg12, %c32 : index
        %18 = arith.addi %17, %c32 : index
        %19 = arith.cmpi slt, %17, %c0 : index
        %20 = arith.select %19, %18, %17 : index
        %21 = arith.index_cast %arg12 : index to i32
        affine.store %cst_0, %alloca_3[] : memref<f32>
        affine.store %cst_0, %alloca_2[] : memref<f32>
        affine.for %arg13 = 0 to #map(%arg12)[%4] {
          %38 = affine.load %arg0[%arg12 + %arg13 * 1024 + %arg11 * symbol(%4)] : memref<?xf32>
          %acc = affine.load %alloca_3[] : memref<f32>
          %39 = arith.addf %acc, %38 : f32
          affine.store %39, %alloca_3[] : memref<f32>
          %40 = arith.mulf %38, %38 : f32
          %acc2 = affine.load %alloca_2[] : memref<f32>
          %41 = arith.addf %acc2, %40 : f32
          affine.store %41, %alloca_2[] : memref<f32>
        }
        %22 = affine.load %alloca_3[] : memref<f32>
        affine.store %22, %alloca_5[] : memref<f32>
        %23:2 = scf.while (%arg13 = %c16_i32, %arg14 = %22) : (i32, f32) -> (f32, i32) {
          %38 = arith.cmpi sgt, %arg13, %c0_i32 : i32
          scf.condition(%38) %arg14, %arg13 : f32, i32
        } do {
        ^bb0(%arg13: f32, %arg14: i32):
          %38 = affine.load %alloca_5[] : memref<f32>
          %39 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %38, %arg14, %c31_i32) : (i32, f32, i32, i32) -> f32
          %40 = arith.addf %arg13, %39 : f32
          affine.store %40, %alloca_5[] : memref<f32>
          %41 = arith.shrsi %arg14, %c1_i32 : i32
          scf.yield %41, %40 : i32, f32
        }
        %24 = affine.load %alloca_2[] : memref<f32>
        affine.store %24, %alloca_6[] : memref<f32>
        %25:2 = scf.while (%arg13 = %c16_i32, %arg14 = %24) : (i32, f32) -> (f32, i32) {
          %38 = arith.cmpi sgt, %arg13, %c0_i32 : i32
          scf.condition(%38) %arg14, %arg13 : f32, i32
        } do {
        ^bb0(%arg13: f32, %arg14: i32):
          %38 = affine.load %alloca_6[] : memref<f32>
          %39 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %38, %arg14, %c31_i32) : (i32, f32, i32, i32) -> f32
          %40 = arith.addf %arg13, %39 : f32
          affine.store %40, %alloca_6[] : memref<f32>
          %41 = arith.shrsi %arg14, %c1_i32 : i32
          scf.yield %41, %40 : i32, f32
        }
        affine.store %23#0, %alloca[%arg12 floordiv 32] : memref<32xf32>
        affine.store %25#0, %alloca_1[%arg12 floordiv 32] : memref<32xf32>
        "polygeist.barrier"(%arg12, %c0, %c0) : (index, index, index) -> ()
        %26:2 = affine.if #set(%arg12) -> (f32, f32) {
          %38 = memref.load %alloca[%20] : memref<32xf32>
          %39 = memref.load %alloca_1[%20] : memref<32xf32>
          affine.yield %38, %39 : f32, f32
        } else {
          affine.yield %cst_0, %cst_0 : f32, f32
        }
        affine.store %26#0, %alloca_7[] : memref<f32>
        %27:2 = scf.while (%arg13 = %c16_i32, %arg14 = %26#0) : (i32, f32) -> (f32, i32) {
          %38 = arith.cmpi sgt, %arg13, %c0_i32 : i32
          scf.condition(%38) %arg14, %arg13 : f32, i32
        } do {
        ^bb0(%arg13: f32, %arg14: i32):
          %38 = affine.load %alloca_7[] : memref<f32>
          %39 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %38, %arg14, %c31_i32) : (i32, f32, i32, i32) -> f32
          %40 = arith.addf %arg13, %39 : f32
          affine.store %40, %alloca_7[] : memref<f32>
          %41 = arith.shrsi %arg14, %c1_i32 : i32
          scf.yield %41, %40 : i32, f32
        }
        affine.store %26#1, %alloca_8[] : memref<f32>
        %28:2 = scf.while (%arg13 = %c16_i32, %arg14 = %26#1) : (i32, f32) -> (f32, i32) {
          %38 = arith.cmpi sgt, %arg13, %c0_i32 : i32
          scf.condition(%38) %arg14, %arg13 : f32, i32
        } do {
        ^bb0(%arg13: f32, %arg14: i32):
          %38 = affine.load %alloca_8[] : memref<f32>
          %39 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %38, %arg14, %c31_i32) : (i32, f32, i32, i32) -> f32
          %40 = arith.addf %arg13, %39 : f32
          affine.store %40, %alloca_8[] : memref<f32>
          %41 = arith.shrsi %arg14, %c1_i32 : i32
          scf.yield %41, %40 : i32, f32
        }
        %29 = arith.divf %27#0, %5 : f32
        %30 = arith.divf %28#0, %5 : f32
        %31 = arith.mulf %29, %29 : f32
        %32 = arith.subf %30, %31 : f32
        %33 = arith.addf %32, %cst : f32
        %34 = func.call @__nv_rsqrtf(%33) : (f32) -> f32
        %35 = arith.cmpi eq, %21, %c0_i32 : i32
        %36 = arith.andi %8, %35 : i1
        scf.if %36 {
          affine.store %29, %arg4[%arg11] : memref<?xf32>
        }
        %37 = arith.andi %10, %35 : i1
        scf.if %37 {
          affine.store %34, %arg5[%arg11] : memref<?xf32>
        }
        affine.for %arg13 = 0 to #map(%arg12)[%4] {
          %38 = arith.muli %arg13, %c1024 : index
          %39 = arith.addi %38, %arg12 : index
          %40 = affine.load %arg0[%arg12 + %arg13 * 1024 + %arg11 * symbol(%4)] : memref<?xf32>
          %41 = arith.subf %40, %29 : f32
          %42 = arith.mulf %34, %41 : f32
          %43 = arith.cmpi slt, %39, %c0 : index
          %44 = arith.subi %c-1, %39 : index
          %45 = arith.select %43, %44, %39 : index
          %46 = arith.divsi %45, %2 : index
          %47 = arith.subi %c-1, %46 : index
          %48 = arith.select %43, %47, %46 : index
          %49 = arith.addi %48, %14 : index
          %50 = memref.load %arg1[%49] : memref<?xf32>
          %51 = arith.mulf %42, %50 : f32
          %52 = memref.load %arg2[%49] : memref<?xf32>
          %53 = arith.addf %51, %52 : f32
          affine.store %53, %arg3[%arg12 + %arg13 * 1024 + %arg11 * symbol(%4)] : memref<?xf32>
        }
      }
    }
    return
  }
  func.func private @__nv_rsqrtf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
