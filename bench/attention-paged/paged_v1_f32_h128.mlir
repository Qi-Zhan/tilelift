#map = affine_map<(d0) -> (d0 floordiv 2)>
#set = affine_set<(d0) : (d0 mod 32 == 0)>
#set1 = affine_set<(d0) : (-d0 + (d0 floordiv 32) * 32 + 3 >= 0)>
#set2 = affine_set<(d0, d1) : (d0 * -8 - (d1 mod 32) floordiv 4 + 127 >= 0)>
#set3 = affine_set<(d0) : (d0 floordiv 32 == 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_attention_paged_v1_f32_h128(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: f32, %arg6: memref<?xi32>, %arg7: memref<?xi32>, %arg8: memref<?xf32>, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i32 = arith.constant 0 : i32
    %c128 = arith.constant 128 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c-4 = arith.constant -4 : index
    %c-16 = arith.constant -16 : index
    %c127 = arith.constant 127 : index
    %c-8 = arith.constant -8 : index
    %c16 = arith.constant 16 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c31_i32 = arith.constant 31 : i32
    %c-1 = arith.constant -1 : index
    %c32 = arith.constant 32 : index
    %c15_i32 = arith.constant 15 : i32
    %c64_i32 = arith.constant 64 : i32
    %c8_i32 = arith.constant 8 : i32
    %cst = arith.constant 9.99999997E-7 : f32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %c-1_i32 = arith.constant -1 : i32
    %cst_1 = arith.constant -3.40282347E+38 : f32
    %cst_2 = arith.constant 0.000000e+00 : f32
    %c4_i32 = arith.constant 4 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c16_i32 = arith.constant 16 : i32
    %0 = arith.index_cast %arg10 : i32 to index
    %1 = arith.index_cast %arg9 : i32 to index
    %2 = llvm.mlir.zero : !llvm.ptr
    %3 = "polygeist.pointer2memref"(%2) : (!llvm.ptr) -> memref<?xi8>
    %4 = "polygeist.stream2token"(%3) : (memref<?xi8>) -> !async.token
    %token = async.execute [%4] {
      %5 = llvm.mlir.undef : i32
      %6 = llvm.mlir.undef : f32
      %7 = "polygeist.memref2pointer"(%arg8) : (memref<?xf32>) -> !llvm.ptr
      %8 = llvm.icmp "eq" %7, %2 : !llvm.ptr
      %9 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
      %10 = arith.extsi %arg14 : i32 to i64
      %11 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
      %12 = "polygeist.memref2pointer"(%arg3) : (memref<?xf32>) -> !llvm.ptr
      %13 = arith.divsi %arg10, %arg4 : i32
      affine.parallel (%arg16, %arg17) = (0, 0) to (symbol(%0), symbol(%1)) {
        %alloca = memref.alloca() : memref<2x32x2xf32>
        %alloca_3 = memref.alloca() : memref<1xi8>
        %alloca_4 = memref.alloca() : memref<8xf32>
        "polygeist.noop"(%arg16, %arg17, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
        %14 = "polygeist.memref2pointer"(%alloca_3) : (memref<1xi8>) -> !llvm.ptr
        %15 = arith.index_cast %arg17 : index to i32
        %16 = arith.index_cast %arg16 : index to i32
        %17 = arith.muli %15, %arg13 : i32
        %18 = arith.index_cast %17 : i32 to index
        %19 = arith.muli %16, %c128_i32 : i32
        %20 = arith.index_cast %19 : i32 to index
        %21 = arith.addi %20, %18 : index
        %22 = arith.muli %21, %c4 : index
        %23 = arith.index_cast %22 : index to i64
        %24 = llvm.getelementptr %9[%23] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %25 = arith.muli %15, %arg12 : i32
        %26 = arith.index_cast %25 : i32 to index
        %27 = arith.divsi %16, %13 : i32
        %28 = arith.muli %27, %arg15 : i32
        %29 = arith.index_cast %28 : i32 to index
        affine.parallel (%arg18) = (0) to (128) {
          "polygeist.noop"(%arg18, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
          %alloca_5 = memref.alloca() : memref<1x4xf32>
          %alloca_6 = memref.alloca() : memref<1xf32>
          %alloca_7 = memref.alloca() : memref<16xf32>
          %alloca_8 = memref.alloca() : memref<32x2xf32>
          %alloca_9 = memref.alloca() : memref<1x2xf32>
          %cast = memref.cast %alloca_6 : memref<1xf32> to memref<?xf32>
          affine.store %6, %alloca_6[0] : memref<1xf32>
          %30 = affine.load %arg7[%arg17] : memref<?xi32>
          %31 = arith.index_cast %30 : i32 to index
          %32 = arith.addi %30, %c15_i32 : i32
          %33 = arith.divsi %32, %c16_i32 : i32
          %34 = arith.index_cast %33 : i32 to index
          %35 = arith.muli %33, %c16_i32 : i32
          %36 = arith.cmpi slt, %35, %30 : i32
          %37 = arith.select %36, %35, %30 : i32
          %38 = arith.remsi %arg18, %c32 : index
          %39 = arith.addi %38, %c32 : index
          %40 = arith.cmpi slt, %38, %c0 : index
          %41 = arith.select %40, %39, %38 : index
          %42 = arith.subi %c-1, %arg18 : index
          %43 = arith.cmpi slt, %arg18, %c0 : index
          %44 = arith.select %43, %42, %arg18 : index
          %45 = arith.divsi %44, %c4 : index
          %46 = arith.subi %c-1, %45 : index
          %47 = arith.select %43, %46, %45 : index
          %48 = arith.subi %c-1, %41 : index
          %49 = arith.cmpi slt, %41, %c0 : index
          %50 = arith.select %49, %48, %41 : index
          %51 = arith.divsi %50, %c4 : index
          %52 = arith.subi %c-1, %51 : index
          %53 = arith.select %49, %52, %51 : index
          %54 = arith.remsi %arg18, %c4 : index
          %55 = arith.addi %54, %c4 : index
          %56 = arith.cmpi slt, %54, %c0 : index
          %57 = arith.select %56, %55, %54 : index
          %58 = arith.index_cast %arg18 : index to i32
          %59 = arith.divsi %58, %c32_i32 : i32
          %60 = arith.index_cast %59 : i32 to index
          %61 = arith.remsi %58, %c32_i32 : i32
          %62 = scf.if %8 -> (f32) {
            scf.yield %cst_2 : f32
          } else {
            %97 = affine.load %arg8[%arg16] : memref<?xf32>
            scf.yield %97 : f32
          }
          %63 = arith.divsi %58, %c2_i32 : i32
          %64 = arith.remsi %58, %c2_i32 : i32
          %65 = arith.remsi %arg18, %c2 : index
          %66 = arith.cmpi slt, %65, %c0 : index
          %67 = arith.addi %65, %c2 : index
          %68 = arith.select %66, %67, %65 : index
          affine.for %arg19 = #map(%arg18) to 32 step 64 {
            %97 = arith.index_cast %arg19 : index to i32
            %98 = arith.muli %97, %c2_i32 : i32
            %99 = arith.addi %64, %98 : i32
            %100 = arith.muli %99, %c2_i32 : i32
            %101 = arith.index_cast %100 : i32 to index
            %102 = arith.muli %101, %c4 : index
            %103 = arith.index_cast %102 : index to i64
            %104 = llvm.getelementptr %24[%103] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %105 = llvm.load %104 : !llvm.ptr -> f32
            memref.store %105, %alloca[%68, %arg19, %c0] : memref<2x32x2xf32>
            %106 = llvm.getelementptr %104[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %107 = llvm.load %106 : !llvm.ptr -> f32
            memref.store %107, %alloca[%68, %arg19, %c1] : memref<2x32x2xf32>
          }
          "polygeist.barrier"(%arg18, %c0, %c0) : (index, index, index) -> ()
          %69 = arith.remsi %63, %c16_i32 : i32
          %70 = arith.muli %69, %c4_i32 : i32
          %71 = arith.index_cast %70 : i32 to index
          %72 = arith.addi %71, %29 : index
          %73 = arith.cmpf une, %62, %cst_2 : f32
          %74 = arith.cmpi eq, %68, %c0 : index
          %75 = scf.for %arg19 = %60 to %34 step %c4 iter_args(%arg20 = %cst_1) -> (f32) {
            %97 = arith.index_cast %arg19 : index to i32
            %98 = arith.addi %arg19, %26 : index
            %99 = memref.load %arg6[%98] : memref<?xi32>
            %100 = arith.extsi %99 : i32 to i64
            %101 = arith.muli %97, %c16_i32 : i32
            %102 = arith.addi %101, %69 : i32
            %103 = arith.muli %100, %10 : i64
            %104 = arith.index_cast %103 : i64 to index
            %105 = arith.addi %72, %104 : index
            %106 = arith.muli %105, %c4 : index
            %107 = arith.index_cast %106 : index to i64
            %108 = llvm.getelementptr %11[%107] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            affine.for %arg21 = 0 to 32 {
              %120 = arith.index_cast %arg21 : index to i32
              %121 = arith.muli %120, %c2_i32 : i32
              %122 = arith.addi %64, %121 : i32
              %123 = arith.muli %122, %c2_i32 : i32
              %124 = arith.divsi %123, %c4_i32 : i32
              %125 = arith.remsi %123, %c4_i32 : i32
              %126 = arith.muli %124, %c64_i32 : i32
              %127 = arith.index_cast %126 : i32 to index
              %128 = arith.index_cast %125 : i32 to index
              %129 = arith.muli %128, %c4 : index
              %130 = arith.index_cast %129 : index to i64
              %131 = arith.muli %127, %c4 : index
              %132 = arith.index_cast %131 : index to i64
              %133 = llvm.getelementptr %108[%132] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %134 = llvm.getelementptr %133[%130] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %135 = llvm.load %134 : !llvm.ptr -> f32
              affine.store %135, %alloca_8[%arg21, 0] : memref<32x2xf32>
              %136 = llvm.getelementptr %134[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %137 = llvm.load %136 : !llvm.ptr -> f32
              affine.store %137, %alloca_8[%arg21, 1] : memref<32x2xf32>
            }
            %109 = memref.load %alloca[%68, %c0, %c0] : memref<2x32x2xf32>
            %110 = memref.load %alloca[%68, %c0, %c1] : memref<2x32x2xf32>
            %111 = affine.load %alloca_8[0, 0] : memref<32x2xf32>
            %112 = affine.load %alloca_8[0, 1] : memref<32x2xf32>
            %113 = arith.mulf %109, %111 : f32
            %114 = arith.mulf %110, %112 : f32
            affine.store %113, %alloca_9[0, 0] : memref<1x2xf32>
            affine.store %114, %alloca_9[0, 1] : memref<1x2xf32>
            affine.for %arg21 = 1 to 32 {
              %120 = memref.load %alloca[%68, %arg21, %c0] : memref<2x32x2xf32>
              %121 = memref.load %alloca[%68, %arg21, %c1] : memref<2x32x2xf32>
              %122 = affine.load %alloca_8[%arg21, 0] : memref<32x2xf32>
              %123 = affine.load %alloca_8[%arg21, 1] : memref<32x2xf32>
              %124 = affine.load %alloca_9[0, 0] : memref<1x2xf32>
              %125 = affine.load %alloca_9[0, 1] : memref<1x2xf32>
              %126 = arith.mulf %120, %122 : f32
              %127 = arith.addf %126, %124 : f32
              %128 = arith.mulf %121, %123 : f32
              %129 = arith.addf %128, %125 : f32
              affine.store %127, %alloca_9[0, 0] : memref<1x2xf32>
              affine.store %129, %alloca_9[0, 1] : memref<1x2xf32>
            }
            %115 = affine.load %alloca_9[0, 0] : memref<1x2xf32>
            %116 = affine.load %alloca_9[0, 1] : memref<1x2xf32>
            %117 = arith.addf %115, %116 : f32
            %118:2 = scf.while (%arg21 = %c1_i32, %arg22 = %117) : (i32, f32) -> (f32, i32) {
              %120 = arith.cmpi sge, %arg21, %c1_i32 : i32
              scf.condition(%120) %arg22, %arg21 : f32, i32
            } do {
            ^bb0(%arg21: f32, %arg22: i32):
              %120 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg21, %arg22, %c31_i32) : (i32, f32, i32, i32) -> f32
              %121 = arith.addf %arg21, %120 : f32
              %122 = arith.divsi %arg22, %c2_i32 : i32
              scf.yield %122, %121 : i32, f32
            }
            %119 = scf.if %74 -> (f32) {
              %120 = arith.mulf %arg5, %118#0 : f32
              %121 = scf.if %73 -> (f32) {
                %127 = arith.subi %102, %30 : i32
                %128 = arith.addi %127, %c1_i32 : i32
                %129 = arith.sitofp %128 : i32 to f32
                %130 = arith.mulf %62, %129 : f32
                scf.yield %130 : f32
              } else {
                scf.yield %cst_2 : f32
              }
              %122 = arith.addf %120, %121 : f32
              %123 = arith.cmpi sge, %102, %30 : i32
              %124 = arith.select %123, %cst_2, %122 : f32
              %125 = llvm.getelementptr %14[%102] : (!llvm.ptr, i32) -> !llvm.ptr, f32
              llvm.store %124, %125 : f32, !llvm.ptr
              %126 = scf.if %123 -> (f32) {
                scf.yield %arg20 : f32
              } else {
                %127 = func.call @__nv_fmaxf(%arg20, %122) : (f32, f32) -> f32
                scf.yield %127 : f32
              }
              scf.yield %126 : f32
            } else {
              scf.yield %arg20 : f32
            }
            scf.yield %119 : f32
          }
          %76:2 = scf.while (%arg19 = %c16_i32, %arg20 = %75) : (i32, f32) -> (f32, i32) {
            %97 = arith.cmpi sge, %arg19, %c2_i32 : i32
            scf.condition(%97) %arg20, %arg19 : f32, i32
          } do {
          ^bb0(%arg19: f32, %arg20: i32):
            %97 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg19, %arg20, %c31_i32) : (i32, f32, i32, i32) -> f32
            %98 = func.call @__nv_fmaxf(%arg19, %97) : (f32, f32) -> f32
            %99 = arith.divsi %arg20, %c2_i32 : i32
            scf.yield %99, %98 : i32, f32
          }
          affine.if #set(%arg18) {
            affine.store %76#0, %alloca_4[%arg18 floordiv 32] : memref<8xf32>
          }
          "polygeist.barrier"(%arg18, %c0, %c0) : (index, index, index) -> ()
          %77 = affine.if #set1(%arg18) -> f32 {
            %97 = memref.load %alloca_4[%41] : memref<8xf32>
            affine.yield %97 : f32
          } else {
            affine.yield %cst_1 : f32
          }
          %78:2 = scf.while (%arg19 = %c2_i32, %arg20 = %77) : (i32, f32) -> (f32, i32) {
            %97 = arith.cmpi sge, %arg19, %c1_i32 : i32
            scf.condition(%97) %arg20, %arg19 : f32, i32
          } do {
          ^bb0(%arg19: f32, %arg20: i32):
            %97 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg19, %arg20, %c31_i32) : (i32, f32, i32, i32) -> f32
            %98 = func.call @__nv_fmaxf(%arg19, %97) : (f32, f32) -> f32
            %99 = arith.divsi %arg20, %c2_i32 : i32
            scf.yield %99, %98 : i32, f32
          }
          %79 = func.call @__nvvm_shfl_sync_idx_f32(%c-1_i32, %78#0, %c0_i32, %c31_i32) : (i32, f32, i32, i32) -> f32
          %80 = arith.index_cast %37 : i32 to index
          %81 = scf.for %arg19 = %arg18 to %80 step %c128 iter_args(%arg20 = %cst_2) -> (f32) {
            %97 = arith.index_cast %arg19 : index to i32
            %98 = llvm.getelementptr %14[%97] : (!llvm.ptr, i32) -> !llvm.ptr, f32
            %99 = llvm.load %98 : !llvm.ptr -> f32
            %100 = arith.subf %99, %79 : f32
            %101 = func.call @__nv_fast_expf(%100) : (f32) -> f32
            llvm.store %101, %98 : f32, !llvm.ptr
            %102 = arith.addf %arg20, %101 : f32
            scf.yield %102 : f32
          }
          %82:2 = scf.while (%arg19 = %c16_i32, %arg20 = %81) : (i32, f32) -> (f32, i32) {
            %97 = arith.cmpi sge, %arg19, %c1_i32 : i32
            scf.condition(%97) %arg20, %arg19 : f32, i32
          } do {
          ^bb0(%arg19: f32, %arg20: i32):
            %97 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg19, %arg20, %c31_i32) : (i32, f32, i32, i32) -> f32
            %98 = arith.addf %arg19, %97 : f32
            %99 = arith.divsi %arg20, %c2_i32 : i32
            scf.yield %99, %98 : i32, f32
          }
          affine.if #set(%arg18) {
            affine.store %82#0, %alloca_4[%arg18 floordiv 32 + 4] : memref<8xf32>
          }
          "polygeist.barrier"(%arg18, %c0, %c0) : (index, index, index) -> ()
          %83 = affine.if #set1(%arg18) -> f32 {
            %97 = arith.addi %41, %c4 : index
            %98 = memref.load %alloca_4[%97] : memref<8xf32>
            affine.yield %98 : f32
          } else {
            affine.yield %82#0 : f32
          }
          %84:2 = scf.while (%arg19 = %c2_i32, %arg20 = %83) : (i32, f32) -> (f32, i32) {
            %97 = arith.cmpi sge, %arg19, %c1_i32 : i32
            scf.condition(%97) %arg20, %arg19 : f32, i32
          } do {
          ^bb0(%arg19: f32, %arg20: i32):
            %97 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg19, %arg20, %c31_i32) : (i32, f32, i32, i32) -> f32
            %98 = arith.addf %arg19, %97 : f32
            %99 = arith.divsi %arg20, %c2_i32 : i32
            scf.yield %99, %98 : i32, f32
          }
          %85 = func.call @__nvvm_shfl_sync_idx_f32(%c-1_i32, %84#0, %c0_i32, %c31_i32) : (i32, f32, i32, i32) -> f32
          %86 = arith.addf %85, %cst : f32
          %87 = func.call @__nv_fast_fdividef(%cst_0, %86) : (f32, f32) -> f32
          scf.for %arg19 = %arg18 to %80 step %c128 {
            %97 = arith.index_cast %arg19 : index to i32
            %98 = llvm.getelementptr %14[%97] : (!llvm.ptr, i32) -> !llvm.ptr, f32
            %99 = llvm.load %98 : !llvm.ptr -> f32
            %100 = arith.mulf %99, %87 : f32
            llvm.store %100, %98 : f32, !llvm.ptr
          }
          "polygeist.barrier"(%arg18, %c0, %c0) : (index, index, index) -> ()
          affine.for %arg19 = 0 to 16 {
            affine.store %cst_2, %alloca_7[%arg19] : memref<16xf32>
          }
          affine.store %cst_2, %alloca_6[0] : memref<1xf32>
          %88 = arith.remsi %61, %c4_i32 : i32
          %89 = arith.muli %88, %c4_i32 : i32
          %90 = arith.divsi %61, %c4_i32 : i32
          %91 = arith.addi %33, %c-1_i32 : i32
          %92 = "polygeist.subindex"(%alloca_5, %c0) : (memref<1x4xf32>, index) -> memref<?xf32>
          %93 = arith.muli %arg18, %c-4 : index
          %94 = arith.muli %47, %c16 : index
          %95:2 = scf.for %arg19 = %60 to %34 step %c4 iter_args(%arg20 = %5, %arg21 = %5) -> (i32, i32) {
            %97 = arith.index_cast %arg19 : index to i32
            %98 = arith.addi %arg19, %26 : index
            %99 = memref.load %arg6[%98] : memref<?xi32>
            %100 = arith.extsi %99 : i32 to i64
            %101 = arith.muli %97, %c16_i32 : i32
            %102 = arith.addi %101, %89 : i32
            %103 = arith.index_cast %102 : i32 to index
            %104 = arith.muli %103, %c4 : index
            %105 = arith.index_cast %104 : index to i64
            %106 = llvm.getelementptr %14[%105] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %107 = llvm.load %106 : !llvm.ptr -> f32
            %108 = llvm.getelementptr %106[1] : (!llvm.ptr) -> !llvm.ptr, f32
            %109 = llvm.load %108 : !llvm.ptr -> f32
            %110 = llvm.getelementptr %106[2] : (!llvm.ptr) -> !llvm.ptr, f32
            %111 = llvm.load %110 : !llvm.ptr -> f32
            %112 = llvm.getelementptr %106[3] : (!llvm.ptr) -> !llvm.ptr, f32
            %113 = llvm.load %112 : !llvm.ptr -> f32
            %114 = arith.muli %100, %10 : i64
            %115 = arith.index_cast %114 : i64 to index
            %116 = arith.addi %29, %115 : index
            %117 = arith.muli %116, %c4 : index
            %118 = arith.index_cast %117 : index to i64
            %119 = llvm.getelementptr %12[%118] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %120 = arith.cmpi eq, %97, %91 : i32
            %121 = arith.subi %arg19, %34 : index
            %122 = arith.addi %121, %c1 : index
            %123 = arith.cmpi eq, %122, %c0 : index
            %124 = arith.muli %arg19, %c-16 : index
            %125:2 = affine.for %arg22 = 0 to 16 iter_args(%arg23 = %arg20, %arg24 = %arg21) -> (i32, i32) {
              %126 = arith.index_cast %arg22 : index to i32
              %127 = arith.muli %126, %c8_i32 : i32
              %128 = arith.addi %90, %127 : i32
              %129:2 = affine.if #set2(%arg22, %arg18) -> (i32, i32) {
                %130 = arith.muli %128, %c16_i32 : i32
                %131 = arith.addi %130, %89 : i32
                %132 = arith.index_cast %131 : i32 to index
                %133 = arith.muli %132, %c4 : index
                %134 = arith.index_cast %133 : index to i64
                %135 = llvm.getelementptr %119[%134] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %136 = llvm.load %135 : !llvm.ptr -> f32
                affine.store %136, %alloca_5[0, 0] : memref<1x4xf32>
                %137 = llvm.getelementptr %135[1] : (!llvm.ptr) -> !llvm.ptr, f32
                %138 = llvm.load %137 : !llvm.ptr -> f32
                affine.store %138, %alloca_5[0, 1] : memref<1x4xf32>
                %139 = llvm.getelementptr %135[2] : (!llvm.ptr) -> !llvm.ptr, f32
                %140 = llvm.load %139 : !llvm.ptr -> f32
                affine.store %140, %alloca_5[0, 2] : memref<1x4xf32>
                %141 = llvm.getelementptr %135[3] : (!llvm.ptr) -> !llvm.ptr, f32
                %142 = llvm.load %141 : !llvm.ptr -> f32
                affine.store %142, %alloca_5[0, 3] : memref<1x4xf32>
                %143 = arith.select %120, %c4_i32, %arg23 : i32
                scf.if %123 {
                  affine.for %arg25 = 0 to 4 {
                    %157 = arith.subi %124, %arg25 : index
                    %158 = arith.addi %157, %93 : index
                    %159 = arith.addi %158, %31 : index
                    %160 = arith.addi %159, %94 : index
                    %161 = arith.addi %160, %c-1 : index
                    %162 = arith.cmpi sge, %161, %c0 : index
                    %163 = scf.if %162 -> (memref<?xf32>) {
                      %165 = "polygeist.subindex"(%92, %arg25) : (memref<?xf32>, index) -> memref<?xf32>
                      scf.yield %165 : memref<?xf32>
                    } else {
                      scf.yield %cast : memref<?xf32>
                    }
                    %164 = affine.load %163[0] : memref<?xf32>
                    affine.store %164, %alloca_5[0, %arg25] : memref<1x4xf32>
                  }
                }
                %144 = affine.load %alloca_5[0, 0] : memref<1x4xf32>
                %145 = affine.load %alloca_5[0, 1] : memref<1x4xf32>
                %146 = affine.load %alloca_5[0, 2] : memref<1x4xf32>
                %147 = affine.load %alloca_5[0, 3] : memref<1x4xf32>
                %148 = arith.mulf %107, %144 : f32
                %149 = arith.mulf %109, %145 : f32
                %150 = arith.mulf %111, %146 : f32
                %151 = arith.mulf %113, %147 : f32
                %152 = arith.addf %148, %149 : f32
                %153 = arith.addf %152, %150 : f32
                %154 = arith.addf %153, %151 : f32
                %155 = affine.load %alloca_7[%arg22] : memref<16xf32>
                %156 = arith.addf %155, %154 : f32
                affine.store %156, %alloca_7[%arg22] : memref<16xf32>
                affine.yield %143, %131 : i32, i32
              } else {
                affine.yield %arg23, %arg24 : i32, i32
              }
              affine.yield %129#0, %129#1 : i32, i32
            }
            scf.yield %125#0, %125#1 : i32, i32
          }
          affine.for %arg19 = 0 to 16 {
            %97 = affine.load %alloca_7[%arg19] : memref<16xf32>
            %98:2 = scf.while (%arg20 = %c2_i32, %arg21 = %97) : (i32, f32) -> (f32, i32) {
              %99 = arith.cmpi sge, %arg20, %c1_i32 : i32
              scf.condition(%99) %arg21, %arg20 : f32, i32
            } do {
            ^bb0(%arg20: f32, %arg21: i32):
              %99 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg20, %arg21, %c31_i32) : (i32, f32, i32, i32) -> f32
              %100 = arith.addf %arg20, %99 : f32
              %101 = arith.divsi %arg21, %c2_i32 : i32
              scf.yield %101, %100 : i32, f32
            }
            affine.store %98#0, %alloca_7[%arg19] : memref<16xf32>
          }
          "polygeist.barrier"(%arg18, %c0, %c0) : (index, index, index) -> ()
          %96:3 = scf.while (%arg19 = %5, %arg20 = %5, %arg21 = %c4_i32) : (i32, i32, i32) -> (i32, i32, i32) {
            %97 = arith.cmpi sgt, %arg21, %c1_i32 : i32
            scf.condition(%97) %arg19, %arg20, %arg21 : i32, i32, i32
          } do {
          ^bb0(%arg19: i32, %arg20: i32, %arg21: i32):
            %97 = arith.divsi %arg21, %c2_i32 : i32
            %98 = arith.cmpi sge, %59, %97 : i32
            %99 = arith.cmpi slt, %59, %arg21 : i32
            %100 = arith.andi %98, %99 : i1
            %101 = arith.select %100, %c16_i32, %arg20 : i32
            scf.if %100 {
              %104 = arith.subi %59, %97 : i32
              %105 = arith.muli %104, %c128_i32 : i32
              %106 = arith.index_cast %105 : i32 to index
              %107 = arith.cmpi eq, %57, %c0 : index
              affine.for %arg22 = 0 to 16 {
                %108 = arith.index_cast %arg22 : index to i32
                %109 = arith.muli %108, %c8_i32 : i32
                %110 = arith.addi %90, %109 : i32
                %111 = arith.muli %arg22, %c-8 : index
                %112 = arith.subi %111, %53 : index
                %113 = arith.addi %112, %c127 : index
                %114 = arith.cmpi sge, %113, %c0 : index
                %115 = arith.andi %114, %107 : i1
                scf.if %115 {
                  %116 = arith.index_cast %110 : i32 to index
                  %117 = affine.load %alloca_7[%arg22] : memref<16xf32>
                  %118 = arith.addi %116, %106 : index
                  %119 = arith.index_cast %118 : index to i32
                  %120 = llvm.getelementptr %14[%119] : (!llvm.ptr, i32) -> !llvm.ptr, f32
                  llvm.store %117, %120 : f32, !llvm.ptr
                }
              }
            }
            "polygeist.barrier"(%arg18, %c0, %c0) : (index, index, index) -> ()
            %102 = arith.cmpi slt, %59, %97 : i32
            %103 = arith.select %102, %c16_i32, %arg19 : i32
            scf.if %102 {
              %104 = arith.muli %59, %c128_i32 : i32
              %105 = arith.index_cast %104 : i32 to index
              %106 = arith.cmpi eq, %57, %c0 : index
              affine.for %arg22 = 0 to 16 {
                %107 = arith.index_cast %arg22 : index to i32
                %108 = arith.muli %107, %c8_i32 : i32
                %109 = arith.addi %90, %108 : i32
                %110 = arith.muli %arg22, %c-8 : index
                %111 = arith.subi %110, %53 : index
                %112 = arith.addi %111, %c127 : index
                %113 = arith.cmpi sge, %112, %c0 : index
                %114 = arith.andi %113, %106 : i1
                scf.if %114 {
                  %115 = arith.index_cast %109 : i32 to index
                  %116 = arith.addi %115, %105 : index
                  %117 = arith.index_cast %116 : index to i32
                  %118 = llvm.getelementptr %14[%117] : (!llvm.ptr, i32) -> !llvm.ptr, f32
                  %119 = llvm.load %118 : !llvm.ptr -> f32
                  %120 = affine.load %alloca_7[%arg22] : memref<16xf32>
                  %121 = arith.addf %120, %119 : f32
                  affine.store %121, %alloca_7[%arg22] : memref<16xf32>
                }
              }
            }
            "polygeist.barrier"(%arg18, %c0, %c0) : (index, index, index) -> ()
            scf.yield %103, %101, %97 : i32, i32, i32
          }
          affine.if #set3(%arg18) {
            %97 = arith.cmpi eq, %57, %c0 : index
            affine.for %arg19 = 0 to 16 {
              %98 = arith.muli %arg19, %c-8 : index
              %99 = arith.subi %98, %53 : index
              %100 = arith.addi %99, %c127 : index
              %101 = arith.cmpi sge, %100, %c0 : index
              %102 = arith.andi %101, %97 : i1
              scf.if %102 {
                %103 = affine.load %alloca_7[%arg19] : memref<16xf32>
                affine.store %103, %arg0[%arg16 * 128 + (%arg17 * symbol(%0)) * 128 + %arg19 * 8 + (%arg18 mod 32) floordiv 4] : memref<?xf32>
              }
            }
          }
        }
      }
      async.yield
    }
    return
  }
  func.func private @__nv_fmaxf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_shfl_sync_idx_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_fast_expf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_fast_fdividef(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
