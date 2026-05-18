#map = affine_map<(d0) -> ((-d0 + 13311) floordiv 1024)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_moe_sum_topk2_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c24576_i64 = arith.constant 24576 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %c12288_i32 = arith.constant 12288 : i32
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %1 = arith.index_cast %arg4 : index to i32
      %2 = arith.extui %1 : i32 to i64
      %3 = arith.muli %2, %c24576_i64 : i64
      affine.parallel (%arg5) = (0) to (1024) {
        "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %arg6 = 0 to #map(%arg5) {
          %4 = arith.muli %arg6, %c1024 : index
          %5 = arith.addi %arg5, %4 : index
          %6 = arith.index_cast %5 : index to i32
          %7 = arith.extsi %6 : i32 to i64
          %8 = affine.for %arg7 = 0 to 2 iter_args(%arg8 = %cst) -> (f32) {
            %9 = arith.index_cast %arg7 : index to i32
            %10 = arith.muli %9, %c12288_i32 : i32
            %11 = arith.extsi %10 : i32 to i64
            %12 = arith.addi %3, %11 : i64
            %13 = arith.addi %12, %7 : i64
            %14 = arith.index_cast %13 : i64 to index
            %15 = "polygeist.subindex"(%arg1, %14) : (memref<?xf32>, index) -> memref<?xf32>
            %16 = func.call @__nvvm_ldg_f(%15) : (memref<?xf32>) -> f32
            %17 = arith.addf %arg8, %16 : f32
            affine.yield %17 : f32
          }
          affine.store %8, %arg0[%arg5 + %arg6 * 1024 + %arg4 * 12288] : memref<?xf32>
        }
      }
    }
    return
  }
  func.func private @__nvvm_ldg_f(memref<?xf32>) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
