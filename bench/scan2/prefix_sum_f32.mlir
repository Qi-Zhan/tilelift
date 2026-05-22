#set = affine_set<(d0) : (d0 == 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_scan2_prefix_sum_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c2_i32 = arith.constant 2 : i32
    %0 = arith.divui %arg2, %c2_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %alloca = memref.alloca() : memref<1xf32>
    "polygeist.noop"(%c0, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
    affine.parallel (%arg4) = (0) to (symbol(%1)) {
      "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
      %2 = arith.index_cast %arg4 : index to i32
      %3 = arith.muli %2, %c2_i32 : i32
      %4 = affine.load %arg1[%arg4 * 2] : memref<?xf32>
      affine.store %4, %alloca[%arg4 * 2] : memref<1xf32>
      %5 = arith.addi %3, %c1_i32 : i32
      %6 = affine.load %arg1[%arg4 * 2 + 1] : memref<?xf32>
      affine.store %6, %alloca[%arg4 * 2 + 1] : memref<1xf32>
      "polygeist.barrier"(%arg4, %c0, %c0) : (index, index, index) -> ()
      %7 = affine.load %alloca[0] : memref<1xf32>
      %8 = affine.load %alloca[1] : memref<1xf32>
      %9 = arith.addf %7, %8 : f32
      %10:3 = scf.while (%arg5 = %c1_i32, %arg6 = %9, %arg7 = %7) : (i32, f32, f32) -> (i32, f32, f32) {
        %11 = arith.cmpi ult, %arg5, %arg3 : i32
        scf.condition(%11) %arg5, %arg6, %arg7 : i32, f32, f32
      } do {
      ^bb0(%arg5: i32, %arg6: f32, %arg7: f32):
        %11 = arith.cmpi sge, %3, %arg5 : i32
        %12:2 = scf.if %11 -> (f32, f32) {
          %14 = arith.subi %3, %arg5 : i32
          %15 = arith.index_cast %14 : i32 to index
          %16 = memref.load %alloca[%15] : memref<1xf32>
          %17 = affine.load %alloca[%arg4 * 2] : memref<1xf32>
          %18 = arith.addf %16, %17 : f32
          %19 = arith.subi %5, %arg5 : i32
          %20 = arith.index_cast %19 : i32 to index
          %21 = memref.load %alloca[%20] : memref<1xf32>
          %22 = affine.load %alloca[%arg4 * 2 + 1] : memref<1xf32>
          %23 = arith.addf %21, %22 : f32
          scf.yield %23, %18 : f32, f32
        } else {
          scf.yield %arg6, %arg7 : f32, f32
        }
        "polygeist.barrier"(%arg4, %c0, %c0) : (index, index, index) -> ()
        affine.store %12#1, %alloca[%arg4 * 2] : memref<1xf32>
        affine.store %12#0, %alloca[%arg4 * 2 + 1] : memref<1xf32>
        "polygeist.barrier"(%arg4, %c0, %c0) : (index, index, index) -> ()
        %13 = arith.muli %arg5, %c2_i32 : i32
        scf.yield %13, %12#0, %12#1 : i32, f32, f32
      }
      affine.if #set(%arg4) {
        affine.store %cst, %arg0[%arg4 * 2] : memref<?xf32>
        %11 = affine.load %alloca[%arg4 * 2] : memref<1xf32>
        affine.store %11, %arg0[%arg4 * 2 + 1] : memref<?xf32>
      } else {
        %11 = affine.load %alloca[%arg4 * 2 - 1] : memref<1xf32>
        affine.store %11, %arg0[%arg4 * 2] : memref<?xf32>
        %12 = affine.load %alloca[%arg4 * 2] : memref<1xf32>
        affine.store %12, %arg0[%arg4 * 2 + 1] : memref<?xf32>
      }
    }
    return
  }
}
