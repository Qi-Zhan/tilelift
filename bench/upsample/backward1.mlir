#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_upsample_backward1(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 0.000000e+00 : f32
    %c2_i64 = arith.constant 2 : i64
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %c255_i64 = arith.constant 255 : i64
    %c256_i64 = arith.constant 256 : i64
    %0 = arith.extsi %arg2 : i32 to i64
    %1 = arith.extsi %arg3 : i32 to i64
    %2 = arith.muli %0, %1 : i64
    %3 = arith.extsi %arg4 : i32 to i64
    %4 = arith.muli %2, %3 : i64
    %5 = arith.extsi %arg5 : i32 to i64
    %6 = arith.muli %4, %5 : i64
    %7 = arith.addi %6, %c255_i64 : i64
    %8 = arith.divsi %7, %c256_i64 : i64
    %9 = arith.trunci %8 : i64 to i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.index_cast %arg5 : i32 to index
    %12 = arith.muli %3, %c2_i64 : i64
    %13 = arith.muli %5, %c2_i64 : i64
    %14 = arith.muli %12, %13 : i64
    %15 = arith.muli %3, %5 : i64
    %16 = arith.muli %1, %15 : i64
    %17 = arith.muli %2, %15 : i64
    %18 = arith.index_cast %17 : i64 to index
    %19 = arith.muli %11, %c2 : index
    affine.parallel (%arg6) = (0) to (symbol(%10)) {
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %20 = arith.index_cast %arg6 : index to i32
      %21 = arith.extui %20 : i32 to i64
      %22 = arith.muli %21, %c256_i64 : i64
      affine.parallel (%arg7) = (0) to (256) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %23 = arith.index_cast %arg7 : index to i32
        %24 = arith.extui %23 : i32 to i64
        %25 = arith.addi %22, %24 : i64
        %26 = arith.remsi %25, %5 : i64
        %27 = arith.index_cast %26 : i64 to index
        %28 = arith.index_cast %25 : i64 to index
        %29 = arith.remsi %28, %11 : index
        %30 = arith.addi %29, %11 : index
        %31 = arith.cmpi slt, %29, %c0 : index
        %32 = arith.select %31, %30, %29 : index
        %33 = arith.divsi %25, %5 : i64
        %34 = arith.remsi %33, %3 : i64
        %35 = arith.muli %34, %c2_i64 : i64
        %36 = arith.muli %35, %13 : i64
        %37 = arith.index_cast %36 : i64 to index
        %38 = arith.muli %34, %5 : i64
        %39 = arith.index_cast %38 : i64 to index
        %40 = arith.divsi %25, %15 : i64
        %41 = arith.remsi %40, %1 : i64
        %42 = arith.muli %41, %14 : i64
        %43 = arith.index_cast %42 : i64 to index
        %44 = arith.muli %41, %15 : i64
        %45 = arith.index_cast %44 : i64 to index
        %46 = arith.divsi %25, %16 : i64
        %47 = arith.muli %46, %1 : i64
        %48 = arith.muli %47, %14 : i64
        %49 = arith.index_cast %48 : i64 to index
        %50 = arith.muli %47, %15 : i64
        %51 = arith.index_cast %50 : i64 to index
        affine.if #set(%arg7, %arg6)[%18] {
          %52 = arith.muli %27, %c2 : index
          %53 = affine.for %arg8 = 0 to 2 iter_args(%arg9 = %cst) -> (f32) {
            %57 = arith.muli %arg8, %19 : index
            %58 = affine.for %arg10 = 0 to 2 iter_args(%arg11 = %arg9) -> (f32) {
              %59 = arith.addi %arg10, %49 : index
              %60 = arith.addi %59, %43 : index
              %61 = arith.addi %60, %37 : index
              %62 = arith.addi %61, %52 : index
              %63 = arith.addi %62, %57 : index
              %64 = memref.load %arg1[%63] : memref<?xf32>
              %65 = arith.addf %arg11, %64 : f32
              affine.yield %65 : f32
            }
            affine.yield %58 : f32
          }
          %54 = arith.addi %51, %45 : index
          %55 = arith.addi %54, %39 : index
          %56 = arith.addi %55, %32 : index
          memref.store %53, %arg0[%56] : memref<?xf32>
        }
      }
    }
    return
  }
  func.func @_Z8ceil_divImiET_S0_T0_(%arg0: i64, %arg1: i32) -> i64 attributes {llvm.linkage = #llvm.linkage<linkonce_odr>} {
    %c-1_i64 = arith.constant -1 : i64
    %0 = arith.extsi %arg1 : i32 to i64
    %1 = arith.addi %arg0, %0 : i64
    %2 = arith.addi %1, %c-1_i64 : i64
    %3 = arith.divsi %2, %0 : i64
    return %3 : i64
  }
}
