#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_relu_i8x4(%arg0: i32, %arg1: memref<?xi32>, %arg2: memref<?xi32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c24_i32 = arith.constant 24 : i32
    %c16_i32 = arith.constant 16 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = arith.index_cast %arg0 : i32 to index
    %1 = arith.addi %arg0, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg3) = (0) to (symbol(%3)) {
      "polygeist.noop"(%arg3, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg4) = (0) to (256) {
        "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%arg4, %arg3)[%0] {
          %4 = affine.load %arg1[%arg4 + %arg3 * 256] : memref<?xi32>
          %5 = arith.andi %4, %c255_i32 : i32
          %6 = arith.trunci %5 : i32 to i8
          %7 = arith.shrsi %4, %c8_i32 : i32
          %8 = arith.andi %7, %c255_i32 : i32
          %9 = arith.trunci %8 : i32 to i8
          %10 = arith.shrsi %4, %c16_i32 : i32
          %11 = arith.andi %10, %c255_i32 : i32
          %12 = arith.trunci %11 : i32 to i8
          %13 = arith.shrsi %4, %c24_i32 : i32
          %14 = arith.andi %13, %c255_i32 : i32
          %15 = arith.trunci %14 : i32 to i8
          %16 = arith.extsi %6 : i8 to i32
          %17 = func.call @__nv_max(%16, %c0_i32) : (i32, i32) -> i32
          %18 = arith.extsi %9 : i8 to i32
          %19 = func.call @__nv_max(%18, %c0_i32) : (i32, i32) -> i32
          %20 = arith.extsi %12 : i8 to i32
          %21 = func.call @__nv_max(%20, %c0_i32) : (i32, i32) -> i32
          %22 = arith.extsi %15 : i8 to i32
          %23 = func.call @__nv_max(%22, %c0_i32) : (i32, i32) -> i32
          %24 = arith.shli %23, %c24_i32 : i32
          %25 = arith.shli %21, %c16_i32 : i32
          %26 = arith.ori %24, %25 : i32
          %27 = arith.shli %19, %c8_i32 : i32
          %28 = arith.ori %26, %27 : i32
          %29 = arith.ori %28, %17 : i32
          affine.store %29, %arg2[%arg4 + %arg3 * 256] : memref<?xi32>
        }
      }
    }
    return
  }
  func.func private @__nv_max(i32, i32) -> i32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
