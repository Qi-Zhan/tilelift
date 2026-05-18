#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_glu_f32(%arg0: i32, %arg1: i32, %arg2: i32, %arg3: memref<?xf32>, %arg4: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 1.000000e+00 : f32
    %c2_i32 = arith.constant 2 : i32
    %c0 = arith.constant 0 : index
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.muli %arg0, %arg1 : i32
    %1 = arith.muli %0, %arg2 : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = arith.addi %1, %c255_i32 : i32
    %4 = arith.divsi %3, %c256_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %arg2 : i32 to index
    %7 = arith.muli %arg1, %arg2 : i32
    %8 = arith.muli %arg1, %c2_i32 : i32
    %9 = arith.muli %8, %arg2 : i32
    affine.parallel (%arg5) = (0) to (symbol(%5)) {
      "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %10 = arith.index_cast %arg5 : index to i32
      %11 = arith.muli %10, %c256_i32 : i32
      affine.parallel (%arg6) = (0) to (256) {
        "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %12 = arith.index_cast %arg6 : index to i32
        %13 = arith.addi %11, %12 : i32
        %14 = arith.index_cast %13 : i32 to index
        %15 = arith.remsi %14, %6 : index
        %16 = arith.addi %15, %6 : index
        %17 = arith.cmpi slt, %15, %c0 : index
        %18 = arith.select %17, %16, %15 : index
        %19 = arith.divsi %13, %arg2 : i32
        %20 = arith.remsi %19, %arg1 : i32
        %21 = arith.muli %20, %arg2 : i32
        %22 = arith.index_cast %21 : i32 to index
        %23 = arith.addi %20, %arg1 : i32
        %24 = arith.muli %23, %arg2 : i32
        %25 = arith.index_cast %24 : i32 to index
        %26 = arith.divsi %13, %arg1 : i32
        %27 = arith.divsi %26, %arg2 : i32
        %28 = arith.muli %27, %9 : i32
        %29 = arith.index_cast %28 : i32 to index
        %30 = arith.muli %27, %7 : i32
        %31 = arith.index_cast %30 : i32 to index
        affine.if #set(%arg6, %arg5)[%2] {
          %32 = arith.addi %29, %22 : index
          %33 = arith.addi %32, %18 : index
          %34 = memref.load %arg3[%33] : memref<?xf32>
          %35 = arith.addi %29, %25 : index
          %36 = arith.addi %35, %18 : index
          %37 = memref.load %arg3[%36] : memref<?xf32>
          %38 = arith.negf %37 : f32
          %39 = math.exp %38 : f32
          %40 = arith.addf %39, %cst : f32
          %41 = arith.divf %cst, %40 : f32
          %42 = arith.mulf %34, %41 : f32
          %43 = arith.addi %31, %22 : index
          %44 = arith.addi %43, %18 : index
          memref.store %42, %arg4[%44] : memref<?xf32>
        }
      }
    }
    return
  }
}
