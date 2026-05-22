#set = affine_set<(d0) : (d0 == 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_scan2_scan_large_arrays_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c2_i32 = arith.constant 2 : i32
    %0 = arith.divui %arg2, %arg3 : i32
    %1 = arith.divui %arg3, %c2_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = arith.index_cast %0 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%3)) {
      %alloca = memref.alloca() : memref<1xf32>
      "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg6) = (0) to (symbol(%2)) {
        "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %5 = arith.index_cast %arg6 : index to i32
        %6 = arith.muli %5, %c2_i32 : i32
        %7 = affine.load %arg1[%arg6 * 2 + (%arg5 * symbol(%2)) * 2] : memref<?xf32>
        affine.store %7, %alloca[%arg6 * 2] : memref<1xf32>
        %8 = arith.addi %6, %c1_i32 : i32
        %9 = affine.load %arg1[%arg6 * 2 + (%arg5 * symbol(%2)) * 2 + 1] : memref<?xf32>
        affine.store %9, %alloca[%arg6 * 2 + 1] : memref<1xf32>
        "polygeist.barrier"(%arg6, %c0, %c0) : (index, index, index) -> ()
        %10 = affine.load %alloca[0] : memref<1xf32>
        %11 = affine.load %alloca[1] : memref<1xf32>
        %12 = arith.addf %10, %11 : f32
        %13:3 = scf.while (%arg7 = %c1_i32, %arg8 = %12, %arg9 = %10) : (i32, f32, f32) -> (i32, f32, f32) {
          %15 = arith.cmpi ult, %arg7, %arg3 : i32
          scf.condition(%15) %arg7, %arg8, %arg9 : i32, f32, f32
        } do {
        ^bb0(%arg7: i32, %arg8: f32, %arg9: f32):
          %15 = arith.cmpi sge, %6, %arg7 : i32
          %16:2 = scf.if %15 -> (f32, f32) {
            %18 = arith.subi %6, %arg7 : i32
            %19 = arith.index_cast %18 : i32 to index
            %20 = memref.load %alloca[%19] : memref<1xf32>
            %21 = affine.load %alloca[%arg6 * 2] : memref<1xf32>
            %22 = arith.addf %20, %21 : f32
            %23 = arith.subi %8, %arg7 : i32
            %24 = arith.index_cast %23 : i32 to index
            %25 = memref.load %alloca[%24] : memref<1xf32>
            %26 = affine.load %alloca[%arg6 * 2 + 1] : memref<1xf32>
            %27 = arith.addf %25, %26 : f32
            scf.yield %27, %22 : f32, f32
          } else {
            scf.yield %arg8, %arg9 : f32, f32
          }
          "polygeist.barrier"(%arg6, %c0, %c0) : (index, index, index) -> ()
          affine.store %16#1, %alloca[%arg6 * 2] : memref<1xf32>
          affine.store %16#0, %alloca[%arg6 * 2 + 1] : memref<1xf32>
          "polygeist.barrier"(%arg6, %c0, %c0) : (index, index, index) -> ()
          %17 = arith.muli %arg7, %c2_i32 : i32
          scf.yield %17, %16#0, %16#1 : i32, f32, f32
        }
        %14 = affine.load %alloca[symbol(%4) - 1] : memref<1xf32>
        affine.store %14, %arg4[%arg5] : memref<?xf32>
        affine.if #set(%arg6) {
          affine.store %cst, %arg0[%arg6 * 2 + (%arg5 * symbol(%2)) * 2] : memref<?xf32>
          %15 = affine.load %alloca[%arg6 * 2] : memref<1xf32>
          affine.store %15, %arg0[%arg6 * 2 + (%arg5 * symbol(%2)) * 2 + 1] : memref<?xf32>
        } else {
          %15 = affine.load %alloca[%arg6 * 2 - 1] : memref<1xf32>
          affine.store %15, %arg0[%arg6 * 2 + (%arg5 * symbol(%2)) * 2] : memref<?xf32>
          %16 = affine.load %alloca[%arg6 * 2] : memref<1xf32>
          affine.store %16, %arg0[%arg6 * 2 + (%arg5 * symbol(%2)) * 2 + 1] : memref<?xf32>
        }
      }
    }
    return
  }
}
