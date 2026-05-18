#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_permute_qkv_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c3_i32 = arith.constant 3 : i32
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %c255_i32 = arith.constant 255 : i32
    %c2_i32 = arith.constant 2 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.divsi %arg4, %arg5 : i32
    %1 = arith.muli %arg2, %arg3 : i32
    %2 = arith.muli %1, %arg4 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %arg2, %c2_i32 : i32
    %5 = arith.muli %4, %arg3 : i32
    %6 = arith.muli %5, %arg4 : i32
    %7 = arith.index_cast %6 : i32 to index
    %8 = arith.addi %2, %c255_i32 : i32
    %9 = arith.divsi %8, %c256_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.index_cast %0 : i32 to index
    %12 = arith.muli %arg3, %0 : i32
    %13 = arith.index_cast %12 : i32 to index
    %14 = arith.muli %arg5, %0 : i32
    %15 = arith.index_cast %14 : i32 to index
    %16 = arith.muli %14, %arg3 : i32
    %17 = arith.muli %arg2, %14 : i32
    %18 = arith.muli %17, %arg3 : i32
    %19 = arith.index_cast %18 : i32 to index
    %20 = arith.muli %15, %c2 : index
    affine.parallel (%arg6) = (0) to (symbol(%10)) {
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %21 = arith.index_cast %arg6 : index to i32
      %22 = arith.muli %21, %c256_i32 : i32
      affine.parallel (%arg7) = (0) to (256) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %23 = arith.index_cast %arg7 : index to i32
        %24 = arith.addi %22, %23 : i32
        %25 = arith.divsi %24, %16 : i32
        %26 = arith.muli %25, %arg3 : i32
        %27 = arith.muli %26, %c3_i32 : i32
        %28 = arith.muli %27, %14 : i32
        %29 = arith.index_cast %28 : i32 to index
        %30 = arith.remsi %24, %16 : i32
        %31 = arith.index_cast %30 : i32 to index
        %32 = arith.remsi %31, %13 : index
        %33 = arith.addi %32, %13 : index
        %34 = arith.cmpi slt, %32, %c0 : index
        %35 = arith.select %34, %33, %32 : index
        %36 = arith.remsi %35, %11 : index
        %37 = arith.addi %36, %11 : index
        %38 = arith.cmpi slt, %36, %c0 : index
        %39 = arith.select %38, %37, %36 : index
        %40 = arith.remsi %30, %12 : i32
        %41 = arith.index_cast %40 : i32 to index
        %42 = arith.remsi %41, %11 : index
        %43 = arith.addi %42, %11 : index
        %44 = arith.cmpi slt, %42, %c0 : index
        %45 = arith.select %44, %43, %42 : index
        %46 = arith.divsi %40, %0 : i32
        %47 = arith.muli %46, %c3_i32 : i32
        %48 = arith.muli %47, %14 : i32
        %49 = arith.index_cast %48 : i32 to index
        %50 = arith.divsi %30, %12 : i32
        %51 = arith.muli %50, %0 : i32
        %52 = arith.index_cast %51 : i32 to index
        affine.if #set(%arg7, %arg6)[%19] {
          %53 = arith.addi %29, %49 : index
          %54 = arith.addi %53, %52 : index
          %55 = arith.addi %54, %45 : index
          %56 = memref.load %arg1[%55] : memref<?xf32>
          affine.store %56, %arg0[%arg7 + %arg6 * 256] : memref<?xf32>
          %57 = arith.addi %55, %15 : index
          %58 = memref.load %arg1[%57] : memref<?xf32>
          affine.store %58, %arg0[%arg7 + %arg6 * 256 + symbol(%3)] : memref<?xf32>
          %59 = arith.addi %54, %20 : index
          %60 = arith.addi %59, %39 : index
          %61 = memref.load %arg1[%60] : memref<?xf32>
          affine.store %61, %arg0[%arg7 + %arg6 * 256 + symbol(%7)] : memref<?xf32>
        }
      }
    }
    return
  }
}
