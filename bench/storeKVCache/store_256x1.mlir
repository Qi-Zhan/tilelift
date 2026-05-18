#set = affine_set<(d0, d1)[s0] : (d1 * -8 + s0 - d0 floordiv 32 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_store_kv_cache_256x1_u64_i32(%arg0: memref<?xi64>, %arg1: memref<?xi64>, %arg2: memref<?xi32>, %arg3: i64, %arg4: memref<?xi64>, %arg5: memref<?xi64>, %arg6: i64, %arg7: i64, %arg8: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c8_i64 = arith.constant 8 : i64
    %c7_i64 = arith.constant 7 : i64
    %c0 = arith.constant 0 : index
    %c-32 = arith.constant -32 : index
    %c-1 = arith.constant -1 : index
    %c32 = arith.constant 32 : index
    %c32_i32 = arith.constant 32 : i32
    %c32_i64 = arith.constant 32 : i64
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.index_cast %arg3 : i64 to index
    %1 = arith.addi %arg3, %c7_i64 : i64
    %2 = arith.divsi %1, %c8_i64 : i64
    %3 = arith.trunci %2 : i64 to i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.index_cast %arg8 : i64 to index
    affine.parallel (%arg9) = (0) to (symbol(%4)) {
      "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %6 = arith.index_cast %arg9 : index to i32
      %7 = arith.muli %6, %c256_i32 : i32
      affine.parallel (%arg10) = (0) to (256) {
        "polygeist.noop"(%arg10, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %8 = arith.index_cast %arg10 : index to i32
        %9 = arith.addi %7, %8 : i32
        %10 = arith.index_cast %9 : i32 to index
        %11 = arith.subi %c-1, %10 : index
        %12 = arith.cmpi slt, %10, %c0 : index
        %13 = arith.select %12, %11, %10 : index
        %14 = arith.divsi %13, %c32 : index
        %15 = arith.subi %c-1, %14 : index
        %16 = arith.select %12, %15, %14 : index
        %17 = arith.divsi %9, %c32_i32 : i32
        %18 = arith.extsi %17 : i32 to i64
        %19 = arith.muli %18, %arg7 : i64
        %20 = arith.index_cast %19 : i64 to index
        %21 = arith.remsi %9, %c32_i32 : i32
        affine.if #set(%arg10, %arg9)[%0] {
          %22 = affine.load %arg2[%arg9 * 8 + %arg10 floordiv 32] : memref<?xi32>
          %23 = arith.extsi %22 : i32 to i64
          %24 = arith.muli %23, %arg6 : i64
          %25 = arith.index_cast %24 : i64 to index
          %26 = arith.extsi %21 : i32 to i64
          %27 = arith.muli %16, %c-32 : index
          affine.for %arg11 = 0 to %5 {
            %28 = arith.index_cast %arg11 : index to i64
            %29 = arith.muli %28, %c32_i64 : i64
            %30 = arith.addi %26, %29 : i64
            %31 = arith.index_cast %30 : i64 to index
            %32 = arith.muli %arg11, %c32 : index
            %33 = arith.addi %32, %10 : index
            %34 = arith.addi %33, %20 : index
            %35 = arith.addi %34, %27 : index
            %36 = memref.load %arg4[%35] : memref<?xi64>
            %37 = arith.addi %31, %25 : index
            memref.store %36, %arg0[%37] : memref<?xi64>
            %38 = memref.load %arg5[%35] : memref<?xi64>
            memref.store %38, %arg1[%37] : memref<?xi64>
          }
        }
      }
    }
    return
  }
}
