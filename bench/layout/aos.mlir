module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_layout_aos_i32(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i32 = arith.constant 0 : i32
    %c16384 = arith.constant 16384 : index
    %c0 = arith.constant 0 : index
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.divsi %arg2, %c256_i32 : i32
    %1 = "polygeist.memref2pointer"(%arg0) : (memref<?xi32>) -> !llvm.ptr
    %2 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%2)) {
      "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %3 = arith.index_cast %arg5 : index to i32
      %4 = arith.muli %3, %c256_i32 : i32
      affine.parallel (%arg6) = (0) to (256) {
        "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %5 = arith.index_cast %arg6 : index to i32
        %6 = arith.addi %4, %5 : i32
        %7 = arith.index_cast %6 : i32 to index
        %8 = arith.muli %7, %c16384 : index
        %9 = arith.index_cast %8 : index to i64
        %10 = llvm.getelementptr %1[%9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %11 = affine.for %arg7 = 0 to 4096 iter_args(%arg8 = %c0_i32) -> (i32) {
          %12 = arith.index_cast %arg7 : index to i32
          %13 = llvm.getelementptr %10[%12] : (!llvm.ptr, i32) -> !llvm.ptr, i32
          %14 = llvm.load %13 : !llvm.ptr -> i32
          %15 = arith.addi %arg8, %14 : i32
          affine.yield %15 : i32
        }
        affine.store %11, %arg1[%arg6 + %arg5 * 256] : memref<?xi32>
      }
    }
    return
  }
}
