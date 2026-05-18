#set = affine_set<(d0, d1) : (d0 + d1 * 64 - 8 >= 0)>
#set1 = affine_set<(d0, d1)[s0] : (-d0 - d1 * 64 + s0 - 65 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution_separable_cols_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c16_i32 = arith.constant 16 : i32
    %c8_i32 = arith.constant 8 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.index_cast %arg4 : i32 to index
    %2 = arith.divsi %arg3, %c16_i32 : i32
    %3 = arith.divsi %arg4, %c8_i32 : i32
    %4 = arith.divsi %3, %c8_i32 : i32
    %5 = arith.index_cast %2 : i32 to index
    %6 = arith.index_cast %4 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%5), symbol(%6)) {
      %alloca = memref.alloca() : memref<16x81xf32>
      "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg8, %arg9) = (0, 0) to (16, 8) {
        "polygeist.noop"(%arg8, %arg9, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %arg10 = 1 to 9 {
          %9 = affine.load %arg1[(%arg10 * symbol(%0)) * 8 + %arg8 + %arg6 * 16 + (%arg9 + %arg7 * 64 - 8) * symbol(%0)] : memref<?xf32>
          affine.store %9, %alloca[%arg8, %arg9 + %arg10 * 8] : memref<16x81xf32>
        }
        %7 = affine.if #set(%arg9, %arg7) -> f32 {
          %9 = affine.load %arg1[%arg8 + %arg6 * 16 + (%arg9 + %arg7 * 64 - 8) * symbol(%0)] : memref<?xf32>
          affine.yield %9 : f32
        } else {
          affine.yield %cst : f32
        }
        affine.store %7, %alloca[%arg8, %arg9] : memref<16x81xf32>
        %8 = affine.if #set1(%arg9, %arg7)[%1] -> f32 {
          %9 = affine.load %arg1[%arg8 + symbol(%0) * 72 + %arg6 * 16 + (%arg9 + %arg7 * 64 - 8) * symbol(%0)] : memref<?xf32>
          affine.yield %9 : f32
        } else {
          affine.yield %cst : f32
        }
        affine.store %8, %alloca[%arg8, %arg9 + 72] : memref<16x81xf32>
        "polygeist.barrier"(%arg8, %arg9, %c0) : (index, index, index) -> ()
        affine.for %arg10 = 1 to 9 {
          %9 = affine.for %arg11 = -8 to 9 iter_args(%arg12 = %cst) -> (f32) {
            %10 = affine.load %arg2[-%arg11 + 8] : memref<?xf32>
            %11 = affine.load %alloca[%arg8, %arg9 + %arg11 + %arg10 * 8] : memref<16x81xf32>
            %12 = arith.mulf %10, %11 : f32
            %13 = arith.addf %arg12, %12 : f32
            affine.yield %13 : f32
          }
          affine.store %9, %arg0[(%arg10 * symbol(%0)) * 8 + %arg8 + %arg6 * 16 + (%arg9 + %arg7 * 64 - 8) * symbol(%0)] : memref<?xf32>
        }
      }
    }
    return
  }
}
