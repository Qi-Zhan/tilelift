module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  memref.global @buffer : memref<1xf32>
  func.func @launch_hecbench_master_scatter_add2_f32(%arg0: memref<?xi32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c32_i32 = arith.constant 32 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c4 = arith.constant 4 : index
    %c8192 = arith.constant 8192 : index
    %c512 = arith.constant 512 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c8192_i32 = arith.constant 8192 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.divsi %arg3, %c8192_i32 : i32
    %1 = arith.addi %0, %c1_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = llvm.mlir.undef : i32
    %4 = arith.muli %arg4, %arg5 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.muli %5, %c4 : index
    %7 = arith.index_cast %6 : index to i64
    %8 = arith.index_cast %arg5 : i32 to index
    %9 = arith.extsi %arg5 : i32 to i64
    scf.parallel (%arg6) = (%c0) to (%2) step (%c1) {
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %10 = arith.index_cast %arg6 : index to i32
      %11 = arith.muli %10, %c8192_i32 : i32
      scf.parallel (%arg7, %arg8) = (%c0, %c0) to (%c32, %c16) step (%c1, %c1) {
        "polygeist.noop"(%arg7, %arg8, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %12 = arith.index_cast %arg8 : index to i32
        %13 = arith.muli %12, %c32_i32 : i32
        %14 = arith.index_cast %arg7 : index to i32
        %15 = arith.addi %13, %14 : i32
        %16 = "polygeist.get_device_global"() <{name = @buffer}> : () -> memref<1xf32>
        %17 = "polygeist.memref2pointer"(%16) : (memref<1xf32>) -> !llvm.ptr
        %18 = llvm.getelementptr %17[%7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %19 = arith.index_cast %15 : i32 to index
        scf.for %arg9 = %19 to %5 step %c512 {
          memref.store %cst, %16[%arg9] : memref<1xf32>
        }
        %20 = llvm.getelementptr %18[%15] : (!llvm.ptr, i32) -> !llvm.ptr, i32
        %21:2 = scf.for %arg9 = %c0 to %c8192 step %c512 iter_args(%arg10 = %3, %arg11 = %3) -> (i32, i32) {
          %22 = arith.index_cast %arg9 : index to i32
          %23 = arith.addi %11, %22 : i32
          %24 = arith.addi %23, %15 : i32
          %25 = arith.cmpi slt, %24, %arg3 : i32
          scf.if %25 {
            %27 = arith.index_cast %24 : i32 to index
            %28 = memref.load %arg0[%27] : memref<?xi32>
            llvm.store %28, %20 : i32, !llvm.ptr
          }
          "polygeist.barrier"(%arg7, %arg8, %c0) : (index, index, index) -> ()
          %26:2 = scf.for %arg12 = %c0 to %c512 step %c16 iter_args(%arg13 = %arg10, %arg14 = %arg11) -> (i32, i32) {
            %27 = arith.index_cast %arg12 : index to i32
            %28 = arith.addi %27, %12 : i32
            %29 = arith.addi %23, %28 : i32
            %30 = arith.cmpi slt, %29, %arg3 : i32
            %31 = arith.select %30, %arg5, %arg13 : i32
            %32 = scf.if %30 -> (i32) {
              %33 = llvm.getelementptr %18[%28] : (!llvm.ptr, i32) -> !llvm.ptr, i32
              %34 = llvm.load %33 : !llvm.ptr -> i32
              %35 = arith.muli %34, %arg5 : i32
              %36 = arith.extsi %29 : i32 to i64
              %37 = arith.muli %36, %9 : i64
              scf.for %arg15 = %arg7 to %8 step %c32 {
                %38 = arith.index_cast %arg15 : index to i32
                %39 = arith.addi %35, %38 : i32
                %40 = arith.index_cast %39 : i32 to index
                %41 = arith.extsi %38 : i32 to i64
                %42 = arith.addi %37, %41 : i64
                %43 = arith.index_cast %42 : i64 to index
                %44 = memref.load %arg1[%43] : memref<?xf32>
                %45 = memref.atomic_rmw addf %44, %16[%40] : (f32, memref<1xf32>) -> f32
              }
              scf.yield %34 : i32
            } else {
              scf.yield %arg14 : i32
            }
            scf.yield %31, %32 : i32, i32
          }
          "polygeist.barrier"(%arg7, %arg8, %c0) : (index, index, index) -> ()
          scf.yield %26#0, %26#1 : i32, i32
        }
        scf.for %arg9 = %19 to %5 step %c512 {
          %22 = memref.load %16[%arg9] : memref<1xf32>
          %23 = memref.atomic_rmw addf %22, %arg2[%arg9] : (f32, memref<?xf32>) -> f32
        }
        scf.yield
      }
      scf.yield
    }
    return
  }
}
