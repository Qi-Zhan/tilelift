module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_resnet_kernel_512_one_128(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    affine.parallel (%arg5) = (0) to (49) {
      %alloca = memref.alloca() : memref<11008xf32>
      "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg6, %arg7) = (0, 0) to (128, 4) {
        "polygeist.noop"(%arg6, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %arg8 = 0 to 4 {
          %9 = affine.load %arg0[%arg6 + %arg8 * 512 + %arg5 * 2048 + %arg7 * 128] : memref<?xf32>
          affine.store %9, %alloca[%arg8 * 512 + %arg6 + %arg7 * 128] : memref<11008xf32>
        }
        %0 = affine.load %arg2[%arg6] : memref<?xf32>
        affine.store %0, %alloca[%arg6 + 10752] : memref<11008xf32>
        %1 = affine.load %arg3[%arg6] : memref<?xf32>
        affine.store %1, %alloca[%arg6 + 10880] : memref<11008xf32>
        affine.store %cst, %alloca[%arg6 + %arg7 * 128 + 10240] : memref<11008xf32>
        "polygeist.barrier"(%arg6, %arg7, %c0) : (index, index, index) -> ()
        affine.for %arg8 = 0 to 512 step 64 {
          affine.for %arg9 = 0 to 16 {
            %9 = affine.load %arg1[%arg6 + %arg8 * 128 + %arg9 * 512 + %arg7 * 128] : memref<?xf32>
            affine.store %9, %alloca[%arg9 * 512 + %arg6 + %arg7 * 128 + 2048] : memref<11008xf32>
          }
          "polygeist.barrier"(%arg6, %arg7, %c0) : (index, index, index) -> ()
          affine.for %arg9 = 0 to 64 {
            %9 = affine.load %alloca[%arg8 + %arg9 + %arg7 * 512] : memref<11008xf32>
            %10 = affine.load %alloca[%arg6 + %arg9 * 128 + 2048] : memref<11008xf32>
            %11 = arith.mulf %9, %10 : f32
            %12 = affine.load %alloca[%arg6 + %arg7 * 128 + 10240] : memref<11008xf32>
            %13 = arith.addf %12, %11 : f32
            affine.store %13, %alloca[%arg6 + %arg7 * 128 + 10240] : memref<11008xf32>
          }
          "polygeist.barrier"(%arg6, %arg7, %c0) : (index, index, index) -> ()
        }
        %2 = affine.load %alloca[%arg6 + 10880] : memref<11008xf32>
        %3 = affine.load %alloca[%arg6 + %arg7 * 128 + 10240] : memref<11008xf32>
        %4 = arith.mulf %2, %3 : f32
        %5 = affine.load %alloca[%arg6 + 10752] : memref<11008xf32>
        %6 = arith.addf %4, %5 : f32
        %7 = arith.cmpf ogt, %6, %cst : f32
        %8 = arith.select %7, %6, %cst : f32
        affine.store %8, %arg4[%arg6 + %arg5 * 512 + %arg7 * 128] : memref<?xf32>
      }
    }
    return
  }
}
