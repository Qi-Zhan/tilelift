#set = affine_set<(d0) : (d0 == 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_add_bias_residual_layernorm_v1_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c31_i32 = arith.constant 31 : i32
    %c5_i32 = arith.constant 5 : i32
    %c32_i32 = arith.constant 32 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c16_i32 = arith.constant 16 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 9.99999997E-7 : f32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.cmpi slt, %arg6, %c256_i32 : i32
    %1 = arith.select %0, %arg6, %c256_i32 : i32
    %2 = arith.index_cast %arg5 : i32 to index
    %3 = arith.index_cast %1 : i32 to index
    %4 = arith.divui %1, %c32_i32 : i32
    %5 = arith.sitofp %arg6 : i32 to f32
    affine.parallel (%arg7) = (0) to (symbol(%2)) {
      %alloca = memref.alloca() : memref<32xf32>
      %alloca_1 = memref.alloca() : memref<32xf32>
      %alloca_2 = memref.alloca() : memref<f32>
      %alloca_3 = memref.alloca() : memref<f32>
      "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %6 = arith.index_cast %arg7 : index to i32
      %7 = arith.muli %6, %arg6 : i32
      affine.parallel (%arg8) = (0) to (symbol(%3)) {
        "polygeist.noop"(%arg8, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_4 = memref.alloca() : memref<1xf32>
        %8 = arith.index_cast %arg8 : index to i32
        %9:3 = scf.while (%arg9 = %c0_i32, %arg10 = %8, %arg11 = %cst) : (i32, i32, f32) -> (f32, i32, i32) {
          %24 = arith.cmpi slt, %arg10, %arg6 : i32
          %25 = arith.cmpi slt, %arg9, %c1_i32 : i32
          %26 = arith.andi %24, %25 : i1
          scf.condition(%26) %arg11, %arg9, %arg10 : f32, i32, i32
        } do {
        ^bb0(%arg9: f32, %arg10: i32, %arg11: i32):
          %24 = arith.addi %7, %arg11 : i32
          %25 = arith.index_cast %24 : i32 to index
          %26 = memref.load %arg0[%25] : memref<?xf32>
          %27 = memref.load %arg1[%25] : memref<?xf32>
          %28 = arith.index_cast %arg11 : i32 to index
          %29 = memref.load %arg2[%28] : memref<?xf32>
          %30 = arith.addf %26, %27 : f32
          %31 = arith.addf %30, %29 : f32
          %32 = arith.addf %arg9, %31 : f32
          %33 = arith.index_cast %arg10 : i32 to index
          memref.store %31, %alloca_4[%33] : memref<1xf32>
          %34 = arith.addi %arg11, %1 : i32
          %35 = arith.addi %arg10, %c1_i32 : i32
          scf.yield %35, %34, %32 : i32, i32, f32
        }
        %10 = arith.andi %8, %c31_i32 : i32
        %11 = arith.index_cast %10 : i32 to index
        %12 = arith.cmpi eq, %10, %c0_i32 : i32
        %13 = arith.shrui %8, %c5_i32 : i32
        %14 = arith.index_cast %13 : i32 to index
        %15:2 = scf.while (%arg9 = %c16_i32, %arg10 = %9#0) : (i32, f32) -> (f32, i32) {
          %24 = arith.cmpi sgt, %arg9, %c0_i32 : i32
          scf.condition(%24) %arg10, %arg9 : f32, i32
        } do {
        ^bb0(%arg9: f32, %arg10: i32):
          %24 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg9, %arg10, %c31_i32) : (i32, f32, i32, i32) -> f32
          %25 = arith.addf %arg9, %24 : f32
          %26 = arith.shrsi %arg10, %c1_i32 : i32
          scf.yield %26, %25 : i32, f32
        }
        scf.if %12 {
          memref.store %15#0, %alloca_1[%14] : memref<32xf32>
        }
        "polygeist.barrier"(%arg8, %c0, %c0) : (index, index, index) -> ()
        %16 = arith.cmpi ult, %8, %4 : i32
        %17 = scf.if %16 -> (f32) {
          %24 = memref.load %alloca_1[%11] : memref<32xf32>
          scf.yield %24 : f32
        } else {
          scf.yield %cst : f32
        }
        %18:2 = scf.while (%arg9 = %c16_i32, %arg10 = %17) : (i32, f32) -> (f32, i32) {
          %24 = arith.cmpi sgt, %arg9, %c0_i32 : i32
          scf.condition(%24) %arg10, %arg9 : f32, i32
        } do {
        ^bb0(%arg9: f32, %arg10: i32):
          %24 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg9, %arg10, %c31_i32) : (i32, f32, i32, i32) -> f32
          %25 = arith.addf %arg9, %24 : f32
          %26 = arith.shrsi %arg10, %c1_i32 : i32
          scf.yield %26, %25 : i32, f32
        }
        affine.if #set(%arg8) {
          %24 = arith.divf %18#0, %5 : f32
          affine.store %24, %alloca_2[] : memref<f32>
        }
        "polygeist.barrier"(%arg8, %c0, %c0) : (index, index, index) -> ()
        %19:3 = scf.while (%arg9 = %c0_i32, %arg10 = %8, %arg11 = %cst) : (i32, i32, f32) -> (f32, i32, i32) {
          %24 = arith.cmpi slt, %arg10, %arg6 : i32
          %25 = arith.cmpi slt, %arg9, %c1_i32 : i32
          %26 = arith.andi %24, %25 : i1
          scf.condition(%26) %arg11, %arg9, %arg10 : f32, i32, i32
        } do {
        ^bb0(%arg9: f32, %arg10: i32, %arg11: i32):
          %24 = arith.index_cast %arg10 : i32 to index
          %25 = memref.load %alloca_4[%24] : memref<1xf32>
          %26 = affine.load %alloca_2[] : memref<f32>
          %27 = arith.subf %25, %26 : f32
          %28 = arith.mulf %27, %27 : f32
          %29 = arith.addf %arg9, %28 : f32
          %30 = arith.addi %arg11, %1 : i32
          %31 = arith.addi %arg10, %c1_i32 : i32
          scf.yield %31, %30, %29 : i32, i32, f32
        }
        %20:2 = scf.while (%arg9 = %c16_i32, %arg10 = %19#0) : (i32, f32) -> (f32, i32) {
          %24 = arith.cmpi sgt, %arg9, %c0_i32 : i32
          scf.condition(%24) %arg10, %arg9 : f32, i32
        } do {
        ^bb0(%arg9: f32, %arg10: i32):
          %24 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg9, %arg10, %c31_i32) : (i32, f32, i32, i32) -> f32
          %25 = arith.addf %arg9, %24 : f32
          %26 = arith.shrsi %arg10, %c1_i32 : i32
          scf.yield %26, %25 : i32, f32
        }
        scf.if %12 {
          memref.store %20#0, %alloca[%14] : memref<32xf32>
        }
        "polygeist.barrier"(%arg8, %c0, %c0) : (index, index, index) -> ()
        %21 = scf.if %16 -> (f32) {
          %24 = memref.load %alloca[%11] : memref<32xf32>
          scf.yield %24 : f32
        } else {
          scf.yield %cst : f32
        }
        %22:2 = scf.while (%arg9 = %c16_i32, %arg10 = %21) : (i32, f32) -> (f32, i32) {
          %24 = arith.cmpi sgt, %arg9, %c0_i32 : i32
          scf.condition(%24) %arg10, %arg9 : f32, i32
        } do {
        ^bb0(%arg9: f32, %arg10: i32):
          %24 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg9, %arg10, %c31_i32) : (i32, f32, i32, i32) -> f32
          %25 = arith.addf %arg9, %24 : f32
          %26 = arith.shrsi %arg10, %c1_i32 : i32
          scf.yield %26, %25 : i32, f32
        }
        affine.if #set(%arg8) {
          %24 = arith.divf %22#0, %5 : f32
          %25 = arith.addf %24, %cst_0 : f32
          affine.store %25, %alloca_3[] : memref<f32>
        }
        "polygeist.barrier"(%arg8, %c0, %c0) : (index, index, index) -> ()
        %23:2 = scf.while (%arg9 = %c0_i32, %arg10 = %8) : (i32, i32) -> (i32, i32) {
          %24 = arith.cmpi slt, %arg10, %arg6 : i32
          %25 = arith.cmpi slt, %arg9, %c1_i32 : i32
          %26 = arith.andi %24, %25 : i1
          scf.condition(%26) %arg9, %arg10 : i32, i32
        } do {
        ^bb0(%arg9: i32, %arg10: i32):
          %24 = arith.index_cast %arg9 : i32 to index
          %25 = memref.load %alloca_4[%24] : memref<1xf32>
          %26 = arith.addi %7, %arg10 : i32
          %27 = arith.index_cast %26 : i32 to index
          %28 = affine.load %alloca_2[] : memref<f32>
          %29 = arith.subf %25, %28 : f32
          %30 = affine.load %alloca_3[] : memref<f32>
          %31 = func.call @__nv_rsqrtf(%30) : (f32) -> f32
          %32 = arith.mulf %29, %31 : f32
          %33 = arith.index_cast %arg10 : i32 to index
          %34 = memref.load %arg3[%33] : memref<?xf32>
          %35 = arith.mulf %32, %34 : f32
          %36 = memref.load %arg4[%33] : memref<?xf32>
          %37 = arith.addf %35, %36 : f32
          memref.store %37, %arg0[%27] : memref<?xf32>
          %38 = arith.addi %arg10, %1 : i32
          %39 = arith.addi %arg9, %c1_i32 : i32
          scf.yield %39, %38 : i32, i32
        }
      }
    }
    return
  }
  func.func private @__nv_rsqrtf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
