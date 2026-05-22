#set = affine_set<(d0, d1, d2)[s0, s1] : (d0 + d1 + d2 * 1024 - s0 >= 0, -d0 - d1 - d2 * 1024 + s0 + s1 - 1 >= 0)>
#set1 = affine_set<(d0, d1)[s0] : (d0 + d1 - s0 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %false = arith.constant false
    %cst = arith.constant 0.000000e+00 : f32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c1024_i32 = arith.constant 1024 : i32
    %0 = arith.divsi %arg3, %c1024_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i32 to index
    %3 = arith.divsi %arg4, %c2_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.index_cast %arg4 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%1)) {
      %alloca = memref.alloca() : memref<1xi8>
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %6 = "polygeist.memref2pointer"(%alloca) : (memref<1xi8>) -> !llvm.ptr
      %7 = arith.index_cast %arg6 : index to i32
      %8 = arith.muli %7, %c1024_i32 : i32
      %9 = arith.addi %7, %c1_i32 : i32
      %10 = arith.muli %9, %c1024_i32 : i32
      affine.parallel (%arg7) = (0) to (1024) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %11 = arith.index_cast %arg7 : index to i32
        %12 = arith.addi %11, %8 : i32
        %13 = affine.load %arg0[%arg7 + %arg6 * 1024] : memref<?xf32>
        %14 = llvm.getelementptr %6[%11] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        llvm.store %13, %14 : f32, !llvm.ptr
        "polygeist.barrier"(%arg7, %c0, %c0) : (index, index, index) -> ()
        %15 = arith.subi %12, %3 : i32
        %16 = affine.for %arg8 = 0 to %5 iter_args(%arg9 = %cst) -> (f32) {
          %17 = arith.index_cast %arg8 : index to i32
          %18 = arith.addi %15, %17 : i32
          %19 = affine.if #set(%arg8, %arg7, %arg6)[%4, %2] -> f32 {
            %20 = affine.if #set1(%arg8, %arg7)[%4] -> i1 {
              %22 = arith.cmpi slt, %18, %10 : i32
              affine.yield %22 : i1
            } else {
              affine.yield %false : i1
            }
            %21 = scf.if %20 -> (f32) {
              %22 = arith.addi %11, %17 : i32
              %23 = arith.subi %22, %3 : i32
              %24 = llvm.getelementptr %6[%23] : (!llvm.ptr, i32) -> !llvm.ptr, f32
              %25 = llvm.load %24 : !llvm.ptr -> f32
              %26 = affine.load %arg2[%arg8] : memref<?xf32>
              %27 = arith.mulf %25, %26 : f32
              %28 = arith.addf %arg9, %27 : f32
              scf.yield %28 : f32
            } else {
              %22 = affine.load %arg0[%arg8 + %arg7 + %arg6 * 1024 - symbol(%4)] : memref<?xf32>
              %23 = affine.load %arg2[%arg8] : memref<?xf32>
              %24 = arith.mulf %22, %23 : f32
              %25 = arith.addf %arg9, %24 : f32
              scf.yield %25 : f32
            }
            affine.yield %21 : f32
          } else {
            affine.yield %arg9 : f32
          }
          affine.yield %19 : f32
        }
        affine.store %16, %arg1[%arg7 + %arg6 * 1024] : memref<?xf32>
      }
    }
    return
  }
}
