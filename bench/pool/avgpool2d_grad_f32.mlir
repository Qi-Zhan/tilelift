#map = affine_map<(d0, d1)[s0, s1] -> ((-d0 - d1 * 256 + s0 * 256 + s1 - 1) floordiv (s0 * 256))>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_pool_avgpool2d_grad_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c-10_i32 = arith.constant -10 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c10_i32 = arith.constant 10 : i32
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %c11_i32 = arith.constant 11 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.muli %arg4, %arg5 : i32
    %1 = arith.muli %0, %arg6 : i32
    %2 = arith.muli %1, %arg7 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.addi %2, %c255_i32 : i32
    %5 = arith.divsi %4, %c256_i32 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.muli %5, %c256_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = llvm.mlir.zero : !llvm.ptr
    %10 = "polygeist.pointer2memref"(%9) : (!llvm.ptr) -> memref<?xi8>
    %11 = "polygeist.stream2token"(%10) : (memref<?xi8>) -> !async.token
    %token = async.execute [%11] {
      %12 = llvm.mlir.undef : f32
      affine.parallel (%arg10) = (0) to (symbol(%6)) {
        "polygeist.noop"(%arg10, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
        %13 = arith.index_cast %arg10 : index to i32
        %14 = arith.muli %13, %c256_i32 : i32
        affine.parallel (%arg11) = (0) to (256) {
          "polygeist.noop"(%arg11, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
          %alloca = memref.alloca() : memref<f32>
          affine.store %12, %alloca[] : memref<f32>
          %15 = arith.index_cast %arg11 : index to i32
          %16 = arith.addi %14, %15 : i32
          %17 = arith.index_cast %16 : i32 to index
          affine.for %arg12 = 0 to #map(%arg11, %arg10)[%6, %3] {
            %18 = arith.muli %arg12, %8 : index
            %19 = arith.addi %17, %18 : index
            %20 = arith.index_cast %19 : index to i32
            %21 = arith.remsi %20, %arg7 : i32
            %22 = arith.addi %21, %c1_i32 : i32
            %23 = arith.divsi %20, %arg7 : i32
            %24 = arith.remsi %23, %arg6 : i32
            %25 = arith.addi %24, %c1_i32 : i32
            %26 = arith.divsi %23, %arg6 : i32
            %27 = arith.remsi %26, %arg5 : i32
            %28 = arith.divsi %26, %arg5 : i32
            %29 = arith.cmpi slt, %25, %c11_i32 : i32
            %30 = scf.if %29 -> (i32) {
              scf.yield %c0_i32 : i32
            } else {
              %51 = arith.addi %24, %c-10_i32 : i32
              %52 = arith.divsi %51, %c4_i32 : i32
              %53 = arith.addi %52, %c1_i32 : i32
              scf.yield %53 : i32
            }
            %31 = arith.cmpi slt, %22, %c11_i32 : i32
            %32 = scf.if %31 -> (i32) {
              scf.yield %c0_i32 : i32
            } else {
              %51 = arith.addi %21, %c-10_i32 : i32
              %52 = arith.divsi %51, %c4_i32 : i32
              %53 = arith.addi %52, %c1_i32 : i32
              scf.yield %53 : i32
            }
            %33 = arith.divsi %25, %c4_i32 : i32
            %34 = arith.addi %33, %c1_i32 : i32
            %35 = func.call @__nv_min(%34, %arg8) : (i32, i32) -> i32
            %36 = arith.divsi %22, %c4_i32 : i32
            %37 = arith.addi %36, %c1_i32 : i32
            %38 = func.call @__nv_min(%37, %arg9) : (i32, i32) -> i32
            affine.store %cst_0, %alloca[] : memref<f32>
            %39 = arith.muli %28, %arg8 : i32
            %40 = arith.muli %39, %arg9 : i32
            %41 = arith.muli %40, %arg5 : i32
            %42 = arith.muli %27, %arg8 : i32
            %43 = arith.muli %42, %arg9 : i32
            %44 = arith.addi %41, %43 : i32
            %45 = arith.index_cast %44 : i32 to index
            %46 = arith.index_cast %35 : i32 to index
            %47 = arith.index_cast %30 : i32 to index
            %48 = arith.index_cast %38 : i32 to index
            %49 = arith.index_cast %32 : i32 to index
            scf.for %arg13 = %47 to %46 step %c1 {
              %51 = arith.index_cast %arg13 : index to i32
              %52 = arith.muli %51, %c4_i32 : i32
              %53 = arith.addi %52, %c-1_i32 : i32
              %54 = arith.addi %52, %c10_i32 : i32
              %55 = arith.muli %51, %arg9 : i32
              scf.for %arg14 = %49 to %48 step %c1 {
                %56 = arith.index_cast %arg14 : index to i32
                %57 = arith.muli %56, %c4_i32 : i32
                %58 = arith.addi %57, %c-1_i32 : i32
                %59 = func.call @__nv_min(%54, %arg6) : (i32, i32) -> i32
                %60 = arith.addi %57, %c10_i32 : i32
                %61 = func.call @__nv_min(%60, %arg7) : (i32, i32) -> i32
                %62 = func.call @__nv_max(%53, %c0_i32) : (i32, i32) -> i32
                %63 = func.call @__nv_max(%58, %c0_i32) : (i32, i32) -> i32
                %64 = arith.subi %59, %62 : i32
                %65 = arith.subi %61, %63 : i32
                %66 = arith.muli %64, %65 : i32
                %67 = arith.addi %55, %56 : i32
                %68 = arith.index_cast %67 : i32 to index
                %69 = arith.addi %68, %45 : index
                %70 = arith.sitofp %66 : i32 to f32
                %71 = arith.divf %cst, %70 : f32
                %72 = memref.load %arg2[%69] : memref<?xf32>
                %73 = arith.mulf %71, %72 : f32
                %74 = affine.load %alloca[] : memref<f32>
                %75 = arith.addf %74, %73 : f32
                affine.store %75, %alloca[] : memref<f32>
              }
            }
            %50 = affine.load %alloca[] : memref<f32>
            affine.store %50, %arg3[%arg11 + %arg10 * 256 + %arg12 * (symbol(%6) * 256)] : memref<?xf32>
          }
        }
      }
      async.yield
    }
    return
  }
  func.func private @__nv_min(i32, i32) -> i32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_max(i32, i32) -> i32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
