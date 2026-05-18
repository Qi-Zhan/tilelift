#map = affine_map<(d0)[s0, s1] -> ((-d0 + s0 + s1 - 1) floordiv s0)>
#set = affine_set<(d0) : (d0 == 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_scan_i32_128(%arg0: i64, %arg1: memref<?xi32>, %arg2: memref<?xi32>, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = llvm.mlir.undef : i32
    %2 = arith.extui %arg3 : i32 to i64
    %3 = arith.index_cast %arg0 : i64 to index
    %4 = arith.index_cast %2 : i64 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      %alloca = memref.alloca() : memref<128xi32>
      "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg5) = (0) to (64) {
        "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %5 = arith.index_cast %arg5 : index to i32
        %6 = arith.muli %5, %c2_i32 : i32
        %7 = arith.addi %6, %c1_i32 : i32
        %8 = arith.addi %6, %c2_i32 : i32
        %9:5 = affine.for %arg6 = 0 to #map(%arg4)[%4, %3] iter_args(%arg7 = %1, %arg8 = %1, %arg9 = %1, %arg10 = %1, %arg11 = %1) -> (i32, i32, i32, i32, i32) {
          %10 = affine.load %arg2[%arg4 * 128 + %arg5 * 2 + (%arg6 * symbol(%4)) * 128] : memref<?xi32>
          affine.store %10, %alloca[%arg5 * 2] : memref<128xi32>
          %11 = affine.load %arg2[%arg4 * 128 + %arg5 * 2 + (%arg6 * symbol(%4)) * 128 + 1] : memref<?xi32>
          affine.store %11, %alloca[%arg5 * 2 + 1] : memref<128xi32>
          %12:4 = scf.while (%arg12 = %arg10, %arg13 = %arg11, %arg14 = %c64_i32, %arg15 = %c1_i32) : (i32, i32, i32, i32) -> (i32, i32, i32, i32) {
            %16 = arith.cmpi sgt, %arg14, %c0_i32 : i32
            scf.condition(%16) %arg12, %arg13, %arg15, %arg14 : i32, i32, i32, i32
          } do {
          ^bb0(%arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32):
            "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
            %16 = arith.cmpi slt, %5, %arg15 : i32
            %17:2 = scf.if %16 -> (i32, i32) {
              %20 = arith.muli %arg14, %7 : i32
              %21 = arith.addi %20, %c-1_i32 : i32
              %22 = arith.muli %arg14, %8 : i32
              %23 = arith.addi %22, %c-1_i32 : i32
              %24 = arith.index_cast %23 : i32 to index
              %25 = arith.index_cast %21 : i32 to index
              %26 = memref.load %alloca[%25] : memref<128xi32>
              %27 = memref.load %alloca[%24] : memref<128xi32>
              %28 = arith.addi %27, %26 : i32
              memref.store %28, %alloca[%24] : memref<128xi32>
              scf.yield %23, %21 : i32, i32
            } else {
              scf.yield %arg12, %arg13 : i32, i32
            }
            %18 = arith.muli %arg14, %c2_i32 : i32
            %19 = arith.shrsi %arg15, %c1_i32 : i32
            scf.yield %17#0, %17#1, %19, %18 : i32, i32, i32, i32
          }
          affine.if #set(%arg5) {
            affine.store %c0_i32, %alloca[127] : memref<128xi32>
          }
          %13:5 = scf.while (%arg12 = %arg7, %arg13 = %arg8, %arg14 = %arg9, %arg15 = %c1_i32, %arg16 = %12#2) : (i32, i32, i32, i32, i32) -> (i32, i32, i32, i32, i32) {
            %16 = arith.cmpi slt, %arg15, %c128_i32 : i32
            scf.condition(%16) %arg12, %arg13, %arg14, %arg15, %arg16 : i32, i32, i32, i32, i32
          } do {
          ^bb0(%arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32):
            %16 = arith.shrsi %arg16, %c1_i32 : i32
            "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
            %17 = arith.cmpi slt, %5, %arg15 : i32
            %18:3 = scf.if %17 -> (i32, i32, i32) {
              %20 = arith.muli %16, %7 : i32
              %21 = arith.addi %20, %c-1_i32 : i32
              %22 = arith.muli %16, %8 : i32
              %23 = arith.addi %22, %c-1_i32 : i32
              %24 = arith.index_cast %21 : i32 to index
              %25 = memref.load %alloca[%24] : memref<128xi32>
              %26 = arith.index_cast %23 : i32 to index
              %27 = memref.load %alloca[%26] : memref<128xi32>
              memref.store %27, %alloca[%24] : memref<128xi32>
              %28 = memref.load %alloca[%26] : memref<128xi32>
              %29 = arith.addi %28, %25 : i32
              memref.store %29, %alloca[%26] : memref<128xi32>
              scf.yield %25, %23, %21 : i32, i32, i32
            } else {
              scf.yield %arg12, %arg13, %arg14 : i32, i32, i32
            }
            %19 = arith.muli %arg15, %c2_i32 : i32
            scf.yield %18#0, %18#1, %18#2, %19, %16 : i32, i32, i32, i32, i32
          }
          %14 = affine.load %alloca[%arg5 * 2] : memref<128xi32>
          affine.store %14, %arg1[%arg4 * 128 + %arg5 * 2 + (%arg6 * symbol(%4)) * 128] : memref<?xi32>
          %15 = affine.load %alloca[%arg5 * 2 + 1] : memref<128xi32>
          affine.store %15, %arg1[%arg4 * 128 + %arg5 * 2 + (%arg6 * symbol(%4)) * 128 + 1] : memref<?xi32>
          affine.yield %13#0, %13#1, %13#2, %12#0, %12#1 : i32, i32, i32, i32, i32
        }
      }
    }
    return
  }
  func.func @launch_hecbench_master_scan_bcao_i32_128(%arg0: i64, %arg1: memref<?xi32>, %arg2: memref<?xi32>, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c64_i32 = arith.constant 64 : i32
    %c5_i32 = arith.constant 5 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c128_i32 = arith.constant 128 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = llvm.mlir.undef : i32
    %2 = arith.extui %arg3 : i32 to i64
    %3 = arith.index_cast %arg0 : i64 to index
    %4 = arith.index_cast %2 : i64 to index
    affine.parallel (%arg4) = (0) to (symbol(%0)) {
      %alloca = memref.alloca() : memref<256xi32>
      "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg5) = (0) to (64) {
        "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %5 = arith.index_cast %arg5 : index to i32
        %6 = arith.addi %5, %c64_i32 : i32
        %7 = arith.shrsi %5, %c5_i32 : i32
        %8 = arith.shrsi %6, %c5_i32 : i32
        %9 = arith.addi %5, %7 : i32
        %10 = arith.index_cast %9 : i32 to index
        %11 = arith.addi %6, %8 : i32
        %12 = arith.index_cast %11 : i32 to index
        %13 = arith.muli %5, %c2_i32 : i32
        %14 = arith.addi %13, %c1_i32 : i32
        %15 = arith.addi %13, %c2_i32 : i32
        %16:5 = affine.for %arg6 = 0 to #map(%arg4)[%4, %3] iter_args(%arg7 = %1, %arg8 = %1, %arg9 = %1, %arg10 = %1, %arg11 = %1) -> (i32, i32, i32, i32, i32) {
          %17 = affine.load %arg2[%arg5 + %arg4 * 128 + (%arg6 * symbol(%4)) * 128] : memref<?xi32>
          memref.store %17, %alloca[%10] : memref<256xi32>
          %18 = affine.load %arg2[%arg5 + %arg4 * 128 + (%arg6 * symbol(%4)) * 128 + 64] : memref<?xi32>
          memref.store %18, %alloca[%12] : memref<256xi32>
          %19:4 = scf.while (%arg12 = %arg10, %arg13 = %arg11, %arg14 = %c64_i32, %arg15 = %c1_i32) : (i32, i32, i32, i32) -> (i32, i32, i32, i32) {
            %23 = arith.cmpi sgt, %arg14, %c0_i32 : i32
            scf.condition(%23) %arg12, %arg13, %arg15, %arg14 : i32, i32, i32, i32
          } do {
          ^bb0(%arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32):
            "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
            %23 = arith.cmpi slt, %5, %arg15 : i32
            %24:2 = scf.if %23 -> (i32, i32) {
              %27 = arith.muli %arg14, %14 : i32
              %28 = arith.addi %27, %c-1_i32 : i32
              %29 = arith.muli %arg14, %15 : i32
              %30 = arith.addi %29, %c-1_i32 : i32
              %31 = arith.shrsi %28, %c5_i32 : i32
              %32 = arith.addi %28, %31 : i32
              %33 = arith.shrsi %30, %c5_i32 : i32
              %34 = arith.addi %30, %33 : i32
              %35 = arith.index_cast %34 : i32 to index
              %36 = arith.index_cast %32 : i32 to index
              %37 = memref.load %alloca[%36] : memref<256xi32>
              %38 = memref.load %alloca[%35] : memref<256xi32>
              %39 = arith.addi %38, %37 : i32
              memref.store %39, %alloca[%35] : memref<256xi32>
              scf.yield %34, %32 : i32, i32
            } else {
              scf.yield %arg12, %arg13 : i32, i32
            }
            %25 = arith.muli %arg14, %c2_i32 : i32
            %26 = arith.shrsi %arg15, %c1_i32 : i32
            scf.yield %24#0, %24#1, %26, %25 : i32, i32, i32, i32
          }
          affine.if #set(%arg5) {
            affine.store %c0_i32, %alloca[130] : memref<256xi32>
          }
          %20:5 = scf.while (%arg12 = %arg7, %arg13 = %arg8, %arg14 = %arg9, %arg15 = %c1_i32, %arg16 = %19#2) : (i32, i32, i32, i32, i32) -> (i32, i32, i32, i32, i32) {
            %23 = arith.cmpi slt, %arg15, %c128_i32 : i32
            scf.condition(%23) %arg12, %arg13, %arg14, %arg15, %arg16 : i32, i32, i32, i32, i32
          } do {
          ^bb0(%arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32):
            %23 = arith.shrsi %arg16, %c1_i32 : i32
            "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
            %24 = arith.cmpi slt, %5, %arg15 : i32
            %25:3 = scf.if %24 -> (i32, i32, i32) {
              %27 = arith.muli %23, %14 : i32
              %28 = arith.addi %27, %c-1_i32 : i32
              %29 = arith.muli %23, %15 : i32
              %30 = arith.addi %29, %c-1_i32 : i32
              %31 = arith.shrsi %28, %c5_i32 : i32
              %32 = arith.addi %28, %31 : i32
              %33 = arith.shrsi %30, %c5_i32 : i32
              %34 = arith.addi %30, %33 : i32
              %35 = arith.index_cast %32 : i32 to index
              %36 = memref.load %alloca[%35] : memref<256xi32>
              %37 = arith.index_cast %34 : i32 to index
              %38 = memref.load %alloca[%37] : memref<256xi32>
              memref.store %38, %alloca[%35] : memref<256xi32>
              %39 = memref.load %alloca[%37] : memref<256xi32>
              %40 = arith.addi %39, %36 : i32
              memref.store %40, %alloca[%37] : memref<256xi32>
              scf.yield %36, %34, %32 : i32, i32, i32
            } else {
              scf.yield %arg12, %arg13, %arg14 : i32, i32, i32
            }
            %26 = arith.muli %arg15, %c2_i32 : i32
            scf.yield %25#0, %25#1, %25#2, %26, %23 : i32, i32, i32, i32, i32
          }
          "polygeist.barrier"(%arg5, %c0, %c0) : (index, index, index) -> ()
          %21 = memref.load %alloca[%10] : memref<256xi32>
          affine.store %21, %arg1[%arg5 + %arg4 * 128 + (%arg6 * symbol(%4)) * 128] : memref<?xi32>
          %22 = memref.load %alloca[%12] : memref<256xi32>
          affine.store %22, %arg1[%arg5 + %arg4 * 128 + (%arg6 * symbol(%4)) * 128 + 64] : memref<?xi32>
          affine.yield %20#0, %20#1, %20#2, %19#0, %19#1 : i32, i32, i32, i32, i32
        }
      }
    }
    return
  }
}
