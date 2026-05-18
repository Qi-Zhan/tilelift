#set = affine_set<(d0, d1) : (-d0 - d1 * 64 + 8731 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_cross_entropy_loss_bwd_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xi64>, %arg4: memref<?xf32>, %arg5: memref<?xi64>, %arg6: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c64_i32 = arith.constant 64 : i32
    %c8732_i32 = arith.constant 8732 : i32
    %c0_i64 = arith.constant 0 : i64
    %c707292_i32 = arith.constant 707292 : i32
    %c0 = arith.constant 0 : index
    affine.parallel (%arg7, %arg8) = (0, 0) to (137, 128) {
      "polygeist.noop"(%arg7, %arg8, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %0 = arith.index_cast %arg8 : index to i32
      %1 = arith.index_cast %arg7 : index to i32
      %2 = arith.muli %1, %c64_i32 : i32
      %3 = arith.muli %0, %c707292_i32 : i32
      affine.parallel (%arg9) = (0) to (64) {
        "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %4 = arith.index_cast %arg9 : index to i32
        %5 = arith.addi %2, %4 : i32
        affine.if #set(%arg9, %arg7) {
          %6 = affine.load %arg3[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xi64>
          %7 = arith.trunci %6 : i64 to i32
          %8 = arith.muli %7, %c8732_i32 : i32
          %9 = arith.addi %3, %8 : i32
          %10 = arith.addi %9, %5 : i32
          %11 = affine.load %arg5[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xi64>
          %12 = arith.cmpi ne, %11, %c0_i64 : i64
          %13 = scf.if %12 -> (f32) {
            %19 = affine.load %arg1[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xf32>
            %20 = affine.load %arg2[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xf32>
            %21 = arith.addf %19, %20 : f32
            %22 = arith.negf %21 : f32
            scf.yield %22 : f32
          } else {
            %19 = affine.load %arg1[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xf32>
            %20 = arith.negf %19 : f32
            scf.yield %20 : f32
          }
          %14 = affine.load %arg4[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xf32>
          %15 = arith.mulf %13, %14 : f32
          %16 = arith.index_cast %10 : i32 to index
          %17 = memref.load %arg0[%16] : memref<?xf32>
          %18 = arith.mulf %15, %17 : f32
          affine.for %arg10 = 0 to 81 {
            %19 = arith.index_cast %arg10 : index to i32
            %20 = affine.load %arg0[%arg9 + %arg10 * 8732 + %arg8 * 707292 + %arg7 * 64] : memref<?xf32>
            %21 = func.call @__nv_fast_expf(%20) : (f32) -> f32
            %22 = arith.mulf %21, %18 : f32
            %23 = arith.cmpi eq, %19, %7 : i32
            %24 = scf.if %23 -> (f32) {
              %25 = arith.subf %15, %22 : f32
              scf.yield %25 : f32
            } else {
              %25 = arith.negf %22 : f32
              scf.yield %25 : f32
            }
            affine.store %24, %arg6[%arg9 + %arg10 * 8732 + %arg8 * 707292 + %arg7 * 64] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fast_expf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
