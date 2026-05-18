#map = affine_map<(d0)[s0] -> ((-d0 + s0 + 511) floordiv 512)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_gelu_base_half_type_repaired(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 4.471500e-02 : f32
    %cst_0 = arith.constant 0.797884583 : f32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %cst_2 = arith.constant 5.000000e-01 : f32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.constant 5184 : index
    %2 = arith.index_cast %arg2 : i32 to index
    affine.parallel (%arg5, %arg6) = (0, 0) to (symbol(%0), symbol(%2)) {
      "polygeist.noop"(%arg5, %arg6, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg7) = (0) to (512) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %arg8 = 0 to #map(%arg7)[%1] {
          %3 = affine.load %arg0[%arg7 + %arg8 * 512 + %arg5 * symbol(%1) + (%arg6 * symbol(%1)) * symbol(%0)] : memref<?xf16>
          %4 = affine.load %arg1[%arg7 + %arg8 * 512] : memref<?xf16>
          %5 = arith.addf %3, %4 : f16
          %6 = arith.extf %5 : f16 to f32
          %7 = arith.mulf %6, %cst_2 : f32
          %8 = arith.mulf %6, %cst : f32
          %9 = arith.mulf %8, %6 : f32
          %10 = arith.mulf %9, %6 : f32
          %11 = arith.addf %6, %10 : f32
          %12 = arith.mulf %11, %cst_0 : f32
          %13 = func.call @__nv_tanhf(%12) : (f32) -> f32
          %14 = arith.addf %13, %cst_1 : f32
          %15 = arith.mulf %7, %14 : f32
          %16 = arith.truncf %15 : f32 to f16
          affine.store %16, %arg0[%arg7 + %arg8 * 512 + %arg5 * symbol(%1) + (%arg6 * symbol(%1)) * symbol(%0)] : memref<?xf16>
        }
      }
    }
    return
  }
  func.func private @__nv_tanhf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
