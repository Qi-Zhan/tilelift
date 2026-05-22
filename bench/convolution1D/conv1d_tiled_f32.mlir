#set = affine_set<(d0, d1) : (-d0 - d1 * 1024 + 1023 >= 0)>
#set1 = affine_set<(d0, d1)[s0] : (d0 + d1 * 1024 - s0 + 1024 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution1d_conv1d_tiled_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1024_i32 = arith.constant 1024 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %c2_i32 = arith.constant 2 : i32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.divsi %arg3, %c1024_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = arith.divsi %arg4, %c2_i32 : i32
    %4 = arith.subi %c1024_i32, %3 : i32
    %5 = arith.index_cast %arg4 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%2)) {
      %alloca = memref.alloca() : memref<1xi8>
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %6 = "polygeist.memref2pointer"(%alloca) : (memref<1xi8>) -> !llvm.ptr
      affine.parallel (%arg7) = (0) to (1024) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %7 = arith.index_cast %arg7 : index to i32
        %8 = arith.cmpi uge, %7, %4 : i32
        scf.if %8 {
          %14 = arith.subi %7, %4 : i32
          %15 = affine.if #set(%arg7, %arg6) -> f32 {
            affine.yield %cst : f32
          } else {
            %17 = affine.load %arg0[%arg7 + %arg6 * 1024 - 1024] : memref<?xf32>
            affine.yield %17 : f32
          }
          %16 = llvm.getelementptr %6[%14] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %15, %16 : f32, !llvm.ptr
        }
        %9 = arith.addi %3, %7 : i32
        %10 = affine.load %arg0[%arg7 + %arg6 * 1024] : memref<?xf32>
        %11 = llvm.getelementptr %6[%9] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        llvm.store %10, %11 : f32, !llvm.ptr
        %12 = arith.cmpi ult, %7, %3 : i32
        scf.if %12 {
          %14 = arith.addi %7, %c1024_i32 : i32
          %15 = arith.addi %14, %3 : i32
          %16 = affine.if #set1(%arg7, %arg6)[%0] -> f32 {
            affine.yield %cst : f32
          } else {
            %18 = affine.load %arg0[%arg7 + %arg6 * 1024 + 1024] : memref<?xf32>
            affine.yield %18 : f32
          }
          %17 = llvm.getelementptr %6[%15] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %16, %17 : f32, !llvm.ptr
        }
        "polygeist.barrier"(%arg7, %c0, %c0) : (index, index, index) -> ()
        %13 = affine.for %arg8 = 0 to %5 iter_args(%arg9 = %cst) -> (f32) {
          %14 = arith.index_cast %arg8 : index to i32
          %15 = arith.addi %7, %14 : i32
          %16 = llvm.getelementptr %6[%15] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %17 = llvm.load %16 : !llvm.ptr -> f32
          %18 = affine.load %arg2[%arg8] : memref<?xf32>
          %19 = arith.mulf %17, %18 : f32
          %20 = arith.addf %arg9, %19 : f32
          affine.yield %20 : f32
        }
        affine.store %13, %arg1[%arg7 + %arg6 * 1024] : memref<?xf32>
      }
    }
    return
  }
}
