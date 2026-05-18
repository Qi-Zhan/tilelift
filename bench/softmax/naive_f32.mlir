#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_softmax_naive_f32(%arg0: i32, %arg1: i32, %arg2: memref<?xf32>, %arg3: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg1 : i32 to index
    %1 = arith.index_cast %arg0 : i32 to index
    %2 = arith.addi %arg0, %c255_i32 : i32
    %3 = arith.divsi %2, %c256_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%4)) {
      "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg5) = (0) to (256) {
        "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%arg5, %arg4)[%1] {
          %5 = affine.load %arg2[(%arg5 + %arg4 * 256) * symbol(%0)] : memref<?xf32>
          %6 = affine.for %arg6 = 0 to %0 iter_args(%arg7 = %5) -> (f32) {
            %8 = affine.load %arg2[%arg6 + (%arg5 + %arg4 * 256) * symbol(%0)] : memref<?xf32>
            %9 = func.call @__nv_fmaxf(%arg7, %8) : (f32, f32) -> f32
            affine.yield %9 : f32
          }
          %7 = affine.for %arg6 = 0 to %0 iter_args(%arg7 = %cst) -> (f32) {
            %8 = affine.load %arg2[%arg6 + (%arg5 + %arg4 * 256) * symbol(%0)] : memref<?xf32>
            %9 = arith.subf %8, %6 : f32
            %10 = math.exp %9 : f32
            %11 = arith.addf %arg7, %10 : f32
            affine.yield %11 : f32
          }
          affine.for %arg6 = 0 to %0 {
            %8 = affine.load %arg2[%arg6 + (%arg5 + %arg4 * 256) * symbol(%0)] : memref<?xf32>
            %9 = arith.subf %8, %6 : f32
            %10 = math.exp %9 : f32
            %11 = arith.divf %10, %7 : f32
            affine.store %11, %arg3[%arg6 + (%arg5 + %arg4 * 256) * symbol(%0)] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fmaxf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
