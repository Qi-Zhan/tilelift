#map = affine_map<(d0) -> (d0)>
#set = affine_set<(d0)[s0] : (-d0 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_softmax_online3_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.index_cast %arg2 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%1)) {
      %alloca = memref.alloca() : memref<1024xf32>
      "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg5) = (0) to (256) {
        "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%arg4)[%1] {
          %2 = func.call @__builtin_inff() : () -> f32
          %3 = arith.negf %2 : f32
          %4 = arith.index_cast %arg5 : index to i32
          %5:2 = affine.for %arg6 = #map(%arg5) to %0 step 256 iter_args(%arg7 = %cst, %arg8 = %3) -> (f32, f32) {
            %13 = affine.load %arg1[%arg5 + %arg4 * symbol(%0) + ((-%arg5 + %arg6) floordiv 256) * 256] : memref<?xf32>
            %14 = arith.cmpf ogt, %13, %arg8 : f32
            %15 = arith.select %14, %13, %arg8 : f32
            %16 = scf.if %14 -> (f32) {
              %20 = arith.subf %arg8, %13 : f32
              %21 = math.exp %20 : f32
              %22 = arith.mulf %arg7, %21 : f32
              scf.yield %22 : f32
            } else {
              scf.yield %arg7 : f32
            }
            %17 = arith.subf %13, %15 : f32
            %18 = math.exp %17 : f32
            %19 = arith.addf %16, %18 : f32
            affine.yield %19, %15 : f32, f32
          }
          affine.store %5#1, %alloca[%arg5] : memref<1024xf32>
          "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
          %6 = scf.while (%arg6 = %c128_i32) : (i32) -> i32 {
            %13 = arith.cmpi sgt, %arg6, %c0_i32 : i32
            scf.condition(%13) %arg6 : i32
          } do {
          ^bb0(%arg6: i32):
            %13 = arith.cmpi slt, %4, %arg6 : i32
            scf.if %13 {
              %15 = affine.load %alloca[%arg5] : memref<1024xf32>
              %16 = arith.addi %4, %arg6 : i32
              %17 = arith.index_cast %16 : i32 to index
              %18 = memref.load %alloca[%17] : memref<1024xf32>
              %19 = func.call @__nv_fmaxf(%15, %18) : (f32, f32) -> f32
              affine.store %19, %alloca[%arg5] : memref<1024xf32>
            }
            "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
            %14 = arith.divsi %arg6, %c2_i32 : i32
            scf.yield %14 : i32
          }
          %7 = affine.load %alloca[0] : memref<1024xf32>
          "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
          %8 = arith.subf %5#1, %7 : f32
          %9 = math.exp %8 : f32
          %10 = arith.mulf %5#0, %9 : f32
          affine.store %10, %alloca[%arg5] : memref<1024xf32>
          "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
          %11 = scf.while (%arg6 = %c128_i32) : (i32) -> i32 {
            %13 = arith.cmpi sgt, %arg6, %c0_i32 : i32
            scf.condition(%13) %arg6 : i32
          } do {
          ^bb0(%arg6: i32):
            %13 = arith.cmpi slt, %4, %arg6 : i32
            scf.if %13 {
              %15 = arith.addi %4, %arg6 : i32
              %16 = arith.index_cast %15 : i32 to index
              %17 = memref.load %alloca[%16] : memref<1024xf32>
              %18 = affine.load %alloca[%arg5] : memref<1024xf32>
              %19 = arith.addf %18, %17 : f32
              affine.store %19, %alloca[%arg5] : memref<1024xf32>
            }
            "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
            %14 = arith.shrsi %arg6, %c1_i32 : i32
            scf.yield %14 : i32
          }
          %12 = affine.load %alloca[0] : memref<1024xf32>
          affine.for %arg6 = #map(%arg5) to %0 step 256 {
            %13 = affine.load %arg1[%arg5 + %arg4 * symbol(%0) + ((-%arg5 + %arg6) floordiv 256) * 256] : memref<?xf32>
            %14 = arith.subf %13, %7 : f32
            %15 = math.exp %14 : f32
            %16 = arith.divf %15, %12 : f32
            affine.store %16, %arg0[%arg5 + %arg4 * symbol(%0) + ((-%arg5 + %arg6) floordiv 256) * 256] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__builtin_inff() -> f32 attributes {llvm.linkage = #llvm.linkage<external>}
  func.func private @__nv_fmaxf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
