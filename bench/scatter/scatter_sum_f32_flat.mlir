#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_scatter_sum_f32_flat(%arg0: memref<?xf32>, %arg1: memref<?xi64>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg6 : i32 to index
    %1 = arith.addi %arg6, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %arg3, %arg4 : i32
    %5 = arith.extsi %arg4 : i32 to i64
    affine.parallel (%arg7) = (0) to (symbol(%3)) {
      "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %6 = arith.index_cast %arg7 : index to i32
      %7 = arith.muli %6, %c256_i32 : i32
      affine.parallel (%arg8) = (0) to (256) {
        "polygeist.noop"(%arg8, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %8 = arith.index_cast %arg8 : index to i32
        %9 = arith.addi %7, %8 : i32
        %10 = arith.divsi %9, %4 : i32
        %11 = arith.remsi %9, %arg4 : i32
        affine.if #set(%arg8, %arg7)[%0] {
          %12 = affine.load %arg1[%arg8 + %arg7 * 256] : memref<?xi64>
          %13 = arith.muli %10, %arg5 : i32
          %14 = arith.muli %13, %arg4 : i32
          %15 = arith.index_cast %14 : i32 to index
          %16 = arith.muli %12, %5 : i64
          %17 = arith.index_cast %16 : i64 to index
          %18 = arith.index_cast %11 : i32 to index
          %19 = arith.addi %18, %17 : index
          %20 = arith.addi %19, %15 : index
          %21 = affine.load %arg0[%arg8 + %arg7 * 256] : memref<?xf32>
          %22 = memref.atomic_rmw addf %21, %arg2[%20] : (f32, memref<?xf32>) -> f32
        }
      }
    }
    return
  }
}
