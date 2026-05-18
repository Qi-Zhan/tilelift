module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_convolution3d_s1_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1_i32 = arith.constant 1 : i32
    %c16_i32 = arith.constant 16 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg8 : i32 to index
    %1 = arith.index_cast %arg4 : i32 to index
    %2 = arith.subi %arg7, %arg8 : i32
    %3 = arith.addi %2, %c1_i32 : i32
    %4 = arith.subi %arg6, %arg8 : i32
    %5 = arith.addi %4, %c1_i32 : i32
    %6 = arith.addi %4, %c16_i32 : i32
    %7 = arith.divsi %6, %c16_i32 : i32
    %8 = arith.addi %2, %c16_i32 : i32
    %9 = arith.divsi %8, %c16_i32 : i32
    %10 = arith.muli %9, %7 : i32
    %11 = arith.index_cast %arg3 : i32 to index
    %12 = arith.index_cast %arg5 : i32 to index
    %13 = arith.index_cast %10 : i32 to index
    %14 = arith.index_cast %arg6 : i32 to index
    %15 = arith.index_cast %arg7 : i32 to index
    affine.parallel (%arg9, %arg10, %arg11) = (0, 0, 0) to (symbol(%11), symbol(%12), symbol(%13)) {
      "polygeist.noop"(%arg9, %arg10, %arg11) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %16 = arith.index_cast %arg9 : index to i32
      %17 = arith.muli %16, %arg4 : i32
      %18 = arith.muli %17, %arg7 : i32
      %19 = arith.muli %18, %arg6 : i32
      %20 = arith.index_cast %19 : i32 to index
      %21 = arith.muli %16, %arg5 : i32
      %22 = arith.muli %21, %3 : i32
      %23 = arith.muli %22, %5 : i32
      %24 = arith.index_cast %23 : i32 to index
      %25 = arith.index_cast %arg10 : index to i32
      %26 = arith.muli %25, %3 : i32
      %27 = arith.muli %26, %5 : i32
      %28 = arith.index_cast %27 : i32 to index
      %29 = arith.index_cast %arg11 : index to i32
      %30 = arith.remui %29, %7 : i32
      %31 = arith.muli %30, %c16_i32 : i32
      %32 = arith.divui %29, %7 : i32
      %33 = arith.muli %32, %c16_i32 : i32
      %34 = arith.addi %24, %28 : index
      affine.parallel (%arg12, %arg13) = (0, 0) to (16, 16) {
        "polygeist.noop"(%arg12, %arg13, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %35 = arith.index_cast %arg13 : index to i32
        %36 = arith.addi %33, %35 : i32
        %37 = arith.index_cast %36 : i32 to index
        %38 = arith.muli %36, %5 : i32
        %39 = arith.index_cast %38 : i32 to index
        %40 = arith.index_cast %arg12 : index to i32
        %41 = arith.addi %31, %40 : i32
        %42 = arith.index_cast %41 : i32 to index
        %43 = arith.cmpi slt, %36, %3 : i32
        %44 = arith.cmpi slt, %41, %5 : i32
        %45 = arith.andi %43, %44 : i1
        scf.if %45 {
          %46 = affine.for %arg14 = 0 to %1 iter_args(%arg15 = %cst) -> (f32) {
            %49 = arith.muli %arg14, %15 : index
            %50 = arith.muli %49, %14 : index
            %51 = affine.for %arg16 = 0 to %0 iter_args(%arg17 = %arg15) -> (f32) {
              %52 = arith.addi %arg16, %37 : index
              %53 = arith.muli %52, %14 : index
              %54 = affine.for %arg18 = 0 to %0 iter_args(%arg19 = %arg17) -> (f32) {
                %55 = arith.addi %arg18, %20 : index
                %56 = arith.addi %55, %42 : index
                %57 = arith.addi %56, %50 : index
                %58 = arith.addi %57, %53 : index
                %59 = memref.load %arg0[%58] : memref<?xf32>
                %60 = affine.load %arg1[%arg18 + ((%arg10 * symbol(%1)) * symbol(%0)) * symbol(%0) + %arg16 * symbol(%0) + (%arg14 * symbol(%0)) * symbol(%0)] : memref<?xf32>
                %61 = arith.mulf %59, %60 : f32
                %62 = arith.addf %arg19, %61 : f32
                affine.yield %62 : f32
              }
              affine.yield %54 : f32
            }
            affine.yield %51 : f32
          }
          %47 = arith.addi %34, %39 : index
          %48 = arith.addi %47, %42 : index
          memref.store %46, %arg2[%48] : memref<?xf32>
        }
      }
    }
    return
  }
}
