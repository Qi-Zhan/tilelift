#set = affine_set<(d0, d1, d2)[s0] : (d0 + d1 * 2 + d2 * 64 + s0 * 2 - 1024 >= 0)>
#set1 = affine_set<(d0, d1, d2)[s0] : (d0 + d1 * 2 + d2 * 64 + s0 * 2 - 1022 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_winograd_conv2d_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    %c1022_i32 = arith.constant 1022 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c1024_i32 = arith.constant 1024 : i32
    %c2_i32 = arith.constant 2 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.index_cast %arg4 : i32 to index
    affine.parallel (%arg5, %arg6) = (0, 0) to (16, 64) {
      "polygeist.noop"(%arg5, %arg6, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %2 = arith.index_cast %arg6 : index to i32
      %3 = arith.muli %2, %c8_i32 : i32
      affine.parallel (%arg7, %arg8) = (0, 0) to (32, 8) {
        "polygeist.noop"(%arg7, %arg8, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca = memref.alloca() : memref<2x2xf32>
        %alloca_0 = memref.alloca() : memref<2x4xf32>
        %alloca_1 = memref.alloca() : memref<4x4xf32>
        %alloca_2 = memref.alloca() : memref<4x4xf32>
        %alloca_3 = memref.alloca() : memref<4x4xf32>
        %4 = arith.index_cast %arg8 : index to i32
        %5 = arith.addi %3, %4 : i32
        %6 = arith.addi %5, %arg4 : i32
        %7 = arith.muli %6, %c2_i32 : i32
        affine.for %arg9 = 0 to 4 {
          affine.for %arg10 = 0 to 4 {
            %8 = affine.if #set(%arg9, %arg7, %arg5)[%0] -> i1 {
              affine.yield %true : i1
            } else {
              %9 = arith.index_cast %arg10 : index to i32
              %10 = arith.addi %7, %9 : i32
              %11 = arith.cmpi sge, %10, %c1024_i32 : i32
              affine.yield %11 : i1
            }
            scf.if %8 {
              affine.store %cst, %alloca_3[%arg9, %arg10] : memref<4x4xf32>
            } else {
              %9 = affine.load %arg0[%arg10 + %arg9 * 1024 + %arg8 * 2 + %arg7 * 2048 + %arg6 * 16 + %arg5 * 65536 + symbol(%0) * 2048 + symbol(%1) * 2] : memref<?xf32>
              affine.store %9, %alloca_3[%arg9, %arg10] : memref<4x4xf32>
            }
          }
        }
        affine.for %arg9 = 0 to 4 {
          %8 = affine.load %alloca_3[0, %arg9] : memref<4x4xf32>
          %9 = affine.load %alloca_3[2, %arg9] : memref<4x4xf32>
          %10 = arith.subf %8, %9 : f32
          affine.store %10, %alloca_2[0, %arg9] : memref<4x4xf32>
          %11 = affine.load %alloca_3[1, %arg9] : memref<4x4xf32>
          %12 = arith.addf %11, %9 : f32
          affine.store %12, %alloca_2[1, %arg9] : memref<4x4xf32>
          %13 = arith.negf %11 : f32
          %14 = arith.addf %13, %9 : f32
          affine.store %14, %alloca_2[2, %arg9] : memref<4x4xf32>
          %15 = affine.load %alloca_3[3, %arg9] : memref<4x4xf32>
          %16 = arith.subf %11, %15 : f32
          affine.store %16, %alloca_2[3, %arg9] : memref<4x4xf32>
        }
        affine.for %arg9 = 0 to 4 {
          %8 = affine.load %alloca_2[%arg9, 0] : memref<4x4xf32>
          %9 = affine.load %alloca_2[%arg9, 2] : memref<4x4xf32>
          %10 = arith.subf %8, %9 : f32
          affine.store %10, %alloca_1[%arg9, 0] : memref<4x4xf32>
          %11 = affine.load %alloca_2[%arg9, 1] : memref<4x4xf32>
          %12 = arith.addf %11, %9 : f32
          affine.store %12, %alloca_1[%arg9, 1] : memref<4x4xf32>
          %13 = arith.negf %11 : f32
          %14 = arith.addf %13, %9 : f32
          affine.store %14, %alloca_1[%arg9, 2] : memref<4x4xf32>
          %15 = affine.load %alloca_2[%arg9, 3] : memref<4x4xf32>
          %16 = arith.subf %11, %15 : f32
          affine.store %16, %alloca_1[%arg9, 3] : memref<4x4xf32>
        }
        affine.for %arg9 = 0 to 4 {
          %8 = affine.load %alloca_1[0, %arg9] : memref<4x4xf32>
          %9 = affine.load %arg1[%arg9] : memref<?xf32>
          %10 = arith.mulf %8, %9 : f32
          %11 = affine.load %alloca_1[1, %arg9] : memref<4x4xf32>
          %12 = affine.load %arg1[%arg9 + 4] : memref<?xf32>
          %13 = arith.mulf %11, %12 : f32
          %14 = arith.addf %10, %13 : f32
          %15 = affine.load %alloca_1[2, %arg9] : memref<4x4xf32>
          %16 = affine.load %arg1[%arg9 + 8] : memref<?xf32>
          %17 = arith.mulf %15, %16 : f32
          %18 = arith.addf %14, %17 : f32
          affine.store %18, %alloca_0[0, %arg9] : memref<2x4xf32>
          %19 = arith.subf %13, %17 : f32
          %20 = affine.load %alloca_1[3, %arg9] : memref<4x4xf32>
          %21 = affine.load %arg1[%arg9 + 12] : memref<?xf32>
          %22 = arith.mulf %20, %21 : f32
          %23 = arith.subf %19, %22 : f32
          affine.store %23, %alloca_0[1, %arg9] : memref<2x4xf32>
        }
        affine.for %arg9 = 0 to 2 {
          %8 = affine.load %alloca_0[%arg9, 0] : memref<2x4xf32>
          %9 = affine.load %alloca_0[%arg9, 1] : memref<2x4xf32>
          %10 = arith.addf %8, %9 : f32
          %11 = affine.load %alloca_0[%arg9, 2] : memref<2x4xf32>
          %12 = arith.addf %10, %11 : f32
          affine.store %12, %alloca[%arg9, 0] : memref<2x2xf32>
          %13 = arith.subf %9, %11 : f32
          %14 = affine.load %alloca_0[%arg9, 3] : memref<2x4xf32>
          %15 = arith.subf %13, %14 : f32
          affine.store %15, %alloca[%arg9, 1] : memref<2x2xf32>
        }
        affine.for %arg9 = 0 to 2 {
          affine.for %arg10 = 0 to 2 {
            %8 = affine.if #set1(%arg9, %arg7, %arg5)[%0] -> i1 {
              affine.yield %true : i1
            } else {
              %10 = arith.index_cast %arg10 : index to i32
              %11 = arith.addi %7, %10 : i32
              %12 = arith.cmpi sge, %11, %c1022_i32 : i32
              affine.yield %12 : i1
            }
            %9 = arith.xori %8, %true : i1
            scf.if %9 {
              %10 = affine.load %alloca[%arg9, %arg10] : memref<2x2xf32>
              affine.store %10, %arg2[%arg10 + %arg9 * 1022 + %arg8 * 2 + %arg7 * 2044 + %arg6 * 16 + %arg5 * 65408 + symbol(%0) * 2044 + symbol(%1) * 2] : memref<?xf32>
            }
          }
        }
      }
    }
    return
  }
}
