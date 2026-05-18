#map = affine_map<(d0)[s0] -> ((-d0 + s0 + 255) floordiv 256)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_dense_embedding_esuhm2_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: memref<?xi32>, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c-1 = arith.constant -1 : index
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.index_cast %arg5 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%1)) {
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %2 = affine.load %arg4[%arg6] : memref<?xi32>
      %3 = arith.index_cast %2 : i32 to index
      %4 = affine.load %arg4[%arg6 + 1] : memref<?xi32>
      %5 = arith.subi %4, %2 : i32
      %6 = arith.index_cast %5 : i32 to index
      %7 = arith.addi %0, %6 : index
      affine.parallel (%arg7) = (0) to (256) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %8 = arith.subi %7, %arg7 : index
        affine.for %arg8 = 0 to #map(%arg7)[%0] {
          %9 = arith.muli %arg8, %c256 : index
          %10 = affine.load %arg1[%arg7 + %arg8 * 256 + %arg6 * symbol(%0)] : memref<?xf32>
          %11 = arith.subi %8, %9 : index
          %12 = arith.addi %11, %c-1 : index
          %13 = arith.cmpi slt, %12, %c0 : index
          %14 = arith.subi %c0, %11 : index
          %15 = arith.select %13, %14, %12 : index
          %16 = arith.divsi %15, %0 : index
          %17 = arith.subi %c-1, %16 : index
          %18 = arith.select %13, %17, %16 : index
          scf.for %arg9 = %c0 to %18 step %c1 {
            %19 = arith.muli %arg9, %0 : index
            %20 = arith.addi %19, %3 : index
            %21 = arith.addi %20, %9 : index
            %22 = arith.addi %21, %arg7 : index
            %23 = memref.load %arg0[%22] : memref<?xf32>
            %24 = arith.addf %23, %10 : f32
            memref.store %24, %arg2[%22] : memref<?xf32>
          }
        }
      }
    }
    return
  }
}
