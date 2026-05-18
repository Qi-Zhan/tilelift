#map = affine_map<(d0, d1)[s0, s1] -> ((-d0 - d1 * 256 + s0 * 256 + s1 - 1) floordiv (s0 * 256))>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_moe_align_count_sort(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: memref<?xi32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1_i32 = arith.constant 1 : i32
    %c0 = arith.constant 0 : index
    %c255_i32 = arith.constant 255 : i32
    %c65535_i32 = arith.constant 65535 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.addi %arg3, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.cmpi slt, %1, %c65535_i32 : i32
    %3 = arith.select %2, %1, %c65535_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.muli %3, %c256_i32 : i32
    %6 = arith.index_cast %arg3 : i32 to index
    %7 = arith.index_cast %5 : i32 to index
    affine.parallel (%arg7) = (0) to (symbol(%4)) {
      "polygeist.noop"(%c0, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %8 = arith.index_cast %arg7 : index to i32
      %9 = arith.muli %8, %c256_i32 : i32
      affine.parallel (%arg8) = (0) to (256) {
        "polygeist.noop"(%arg8, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %10 = arith.index_cast %arg8 : index to i32
        %11 = arith.addi %9, %10 : i32
        %12 = arith.index_cast %11 : i32 to index
        affine.for %arg9 = 0 to #map(%arg8, %arg7)[%4, %6] {
          %13 = arith.muli %arg9, %7 : index
          %14 = arith.addi %12, %13 : index
          %15 = arith.index_cast %14 : index to i32
          %16 = affine.load %arg0[%arg8 + %arg7 * 256 + %arg9 * (symbol(%4) * 256)] : memref<?xi32>
          %17 = arith.cmpi slt, %16, %arg4 : i32
          scf.if %17 {
            %18 = arith.index_cast %16 : i32 to index
            %19 = memref.atomic_rmw addi %c1_i32, %arg2[%18] : (i32, memref<?xi32>) -> i32
            %20 = arith.index_cast %19 : i32 to index
            memref.store %15, %arg1[%20] : memref<?xi32>
          }
        }
      }
    }
    return
  }
}
