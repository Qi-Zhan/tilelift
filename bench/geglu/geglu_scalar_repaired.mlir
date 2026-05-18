#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 * 1280 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_geglu_scalar_repaired(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1280_i64 = arith.constant 1280 : i64
    %c256_i64 = arith.constant 256 : i64
    %c255_i64 = arith.constant 255 : i64
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.707106769 : f32
    %cst_0 = arith.constant 5.000000e-01 : f32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %0 = arith.index_cast %arg2 : i64 to index
    %1 = arith.muli %arg2, %c1280_i64 : i64
    %2 = arith.addi %1, %c255_i64 : i64
    %3 = arith.divsi %2, %c256_i64 : i64
    %4 = arith.trunci %3 : i64 to i32
    %5 = arith.index_cast %4 : i32 to index
    affine.parallel (%arg3) = (0) to (symbol(%5)) {
      "polygeist.noop"(%arg3, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg4) = (0) to (256) {
        "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%arg4, %arg3)[%0] {
          %6 = affine.load %arg1[%arg4 + %arg3 * 256 + ((%arg4 + %arg3 * 256) floordiv 1280) * 1280] : memref<?xf32>
          %7 = affine.load %arg1[%arg4 + %arg3 * 256 + ((%arg4 + %arg3 * 256) floordiv 1280) * 1280 + 1280] : memref<?xf32>
          %8 = arith.mulf %7, %cst_0 : f32
          %9 = arith.mulf %7, %cst : f32
          %10 = func.call @__nv_erff(%9) : (f32) -> f32
          %11 = arith.addf %10, %cst_1 : f32
          %12 = arith.mulf %8, %11 : f32
          %13 = arith.mulf %6, %12 : f32
          affine.store %13, %arg0[%arg4 + %arg3 * 256] : memref<?xf32>
        }
      }
    }
    return
  }
  func.func private @__nv_erff(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
