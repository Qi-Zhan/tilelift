#map = affine_map<()[s0] -> (s0 + 1)>
#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_adam_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %cst = arith.constant 0.899999976 : f32
    %cst_0 = arith.constant 9.990000e-01 : f32
    %cst_1 = arith.constant 9.99999993E-9 : f32
    %cst_2 = arith.constant 2.560000e+02 : f32
    %cst_3 = arith.constant 1.000000e-03 : f32
    %cst_4 = arith.constant 5.000000e-01 : f32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %cst_5 = arith.constant 1.000000e+00 : f32
    %cst_6 = arith.constant 9.99987125E-4 : f32
    %cst_7 = arith.constant 0.100000024 : f32
    %0 = arith.index_cast %arg4 : i32 to index
    %1 = arith.addi %arg4, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg5 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%3)) {
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg7) = (0) to (256) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%arg7, %arg6)[%0] {
          affine.for %arg8 = 1 to #map()[%4] {
            %5 = arith.index_cast %arg8 : index to i32
            %6 = affine.load %arg3[%arg7 + %arg6 * 256] : memref<?xf32>
            %7 = arith.divf %6, %cst_2 : f32
            %8 = affine.load %arg1[%arg7 + %arg6 * 256] : memref<?xf32>
            %9 = arith.mulf %8, %cst : f32
            %10 = arith.mulf %7, %cst_7 : f32
            %11 = arith.addf %9, %10 : f32
            affine.store %11, %arg1[%arg7 + %arg6 * 256] : memref<?xf32>
            %12 = affine.load %arg2[%arg7 + %arg6 * 256] : memref<?xf32>
            %13 = arith.mulf %12, %cst_0 : f32
            %14 = arith.mulf %7, %cst_6 : f32
            %15 = arith.mulf %14, %7 : f32
            %16 = arith.addf %13, %15 : f32
            affine.store %16, %arg2[%arg7 + %arg6 * 256] : memref<?xf32>
            %17 = affine.load %arg1[%arg7 + %arg6 * 256] : memref<?xf32>
            %18 = arith.sitofp %5 : i32 to f32
            %19 = math.powf %cst, %18 : f32
            %20 = arith.subf %cst_5, %19 : f32
            %21 = arith.divf %17, %20 : f32
            %22 = math.powf %cst_0, %18 : f32
            %23 = arith.subf %cst_5, %22 : f32
            %24 = arith.divf %16, %23 : f32
            %25 = arith.addf %24, %cst_1 : f32
            %26 = func.call @__nv_sqrtf(%25) : (f32) -> f32
            %27 = arith.divf %21, %26 : f32
            %28 = affine.load %arg0[%arg7 + %arg6 * 256] : memref<?xf32>
            %29 = arith.mulf %28, %cst_4 : f32
            %30 = arith.addf %27, %29 : f32
            %31 = arith.mulf %30, %cst_3 : f32
            %32 = arith.subf %28, %31 : f32
            affine.store %32, %arg0[%arg7 + %arg6 * 256] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_sqrtf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
