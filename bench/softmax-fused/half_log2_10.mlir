#set = affine_set<(d0, d1)[s0] : (d0 * -32 - d1 * 4 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_softmax_fused_half_log2_10(%arg0: memref<?x1xi16>, %arg1: memref<?x1xi16>, %arg2: memref<?xi8>, %arg3: f32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %cst_1 = arith.constant -1.000000e+04 : f32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c31_i32 = arith.constant 31 : i32
    %c2_i32 = arith.constant 2 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c16_i32 = arith.constant 16 : i32
    %true = arith.constant true
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4_i32 = arith.constant 4 : i32
    %0 = arith.divsi %arg4, %c4_i32 : i32
    %1 = arith.muli %arg6, %arg7 : i32
    %2 = arith.muli %1, %arg4 : i32
    %3 = arith.index_cast %0 : i32 to index
    %4 = arith.index_cast %arg7 : i32 to index
    %5 = arith.index_cast %arg6 : i32 to index
    %6 = arith.index_cast %arg5 : i32 to index
    %7 = llvm.mlir.undef : i32
    %8 = arith.cmpi ne, %arg8, %c1_i32 : i32
    %9 = llvm.mlir.undef : f32
    %10 = arith.mulf %9, %arg3 : f32
    %11 = "polygeist.memref2pointer"(%arg2) : (memref<?xi8>) -> !llvm.ptr
    affine.parallel (%arg9, %arg10, %arg11) = (0, 0, 0) to (symbol(%3), symbol(%4), symbol(%5)) {
      "polygeist.noop"(%arg9, %arg10, %arg11) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %12 = arith.index_cast %arg9 : index to i32
      %13 = arith.index_cast %arg10 : index to i32
      %14 = arith.index_cast %arg11 : index to i32
      %15 = arith.muli %arg7, %14 : i32
      %16 = arith.addi %13, %15 : i32
      %17 = arith.muli %0, %16 : i32
      %18 = arith.addi %12, %17 : i32
      %19 = arith.muli %18, %c4_i32 : i32
      %20 = arith.muli %0, %14 : i32
      %21 = arith.addi %12, %20 : i32
      %22 = arith.muli %21, %c4_i32 : i32
      %23 = arith.muli %12, %c4_i32 : i32
      affine.parallel (%arg12, %arg13) = (0, 0) to (32, 4) {
        "polygeist.noop"(%arg12, %arg13, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca = memref.alloca() : memref<4x1xi16>
        %alloca_2 = memref.alloca() : memref<f32>
        %alloca_3 = memref.alloca() : memref<1xf32>
        %alloca_4 = memref.alloca() : memref<1xf32>
        %alloca_5 = memref.alloca() : memref<4xi8>
        %alloca_6 = memref.alloca() : memref<4x1xi16>
        %alloca_7 = memref.alloca() : memref<1x32xf32>
        %alloca_8 = memref.alloca() : memref<i16>
        %alloca_9 = memref.alloca() : memref<i16>
        %24 = arith.index_cast %arg13 : index to i32
        %25 = arith.addi %19, %24 : i32
        %26 = scf.if %8 -> (i32) {
          %59 = arith.addi %22, %24 : i32
          scf.yield %59 : i32
        } else {
          %59 = arith.addi %23, %24 : i32
          scf.yield %59 : i32
        }
        %27 = arith.subi %2, %25 : i32
        %28 = arith.cmpi sgt, %27, %c1_i32 : i32
        %29 = arith.select %28, %c1_i32, %27 : i32
        %30 = arith.index_cast %arg12 : index to i32
        %31 = arith.muli %25, %arg5 : i32
        %32 = arith.muli %30, %c4_i32 : i32
        %33 = arith.addi %31, %32 : i32
        %34 = arith.index_cast %33 : i32 to index
        %35 = arith.muli %26, %arg5 : i32
        %36 = arith.addi %35, %32 : i32
        %37 = arith.index_cast %36 : i32 to index
        %38 = arith.index_cast %29 : i32 to index
        %39 = "polygeist.memref2pointer"(%alloca_6) : (memref<4x1xi16>) -> !llvm.ptr
        %40 = llvm.getelementptr %39[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %41 = "polygeist.memref2pointer"(%alloca_5) : (memref<4xi8>) -> !llvm.ptr
        %42 = llvm.getelementptr %41[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %43 = llvm.getelementptr %41[2] : (!llvm.ptr) -> !llvm.ptr, i8
        %44 = llvm.getelementptr %41[3] : (!llvm.ptr) -> !llvm.ptr, i8
        %45:3 = scf.for %arg14 = %c0 to %38 step %c1 iter_args(%arg15 = %7, %arg16 = %7, %arg17 = %7) -> (i32, i32, i32) {
          %59 = arith.index_cast %arg14 : index to i32
          %60 = arith.muli %59, %arg5 : i32
          %61:3 = affine.for %arg18 = 0 to 32 step 4 iter_args(%arg19 = %arg15, %arg20 = %arg16, %arg21 = %arg17) -> (i32, i32, i32) {
            %62 = arith.index_cast %arg18 : index to i32
            %63 = arith.muli %62, %c32_i32 : i32
            %64 = arith.addi %32, %63 : i32
            %65 = arith.cmpi slt, %64, %arg5 : i32
            %66 = arith.select %65, %arg19, %c4_i32 : i32
            %67 = arith.select %65, %c4_i32, %arg20 : i32
            %68 = affine.if #set(%arg18, %arg12)[%6] -> i32 {
              %69 = arith.addi %60, %63 : i32
              %70 = arith.index_cast %69 : i32 to index
              %71 = arith.addi %70, %34 : index
              %72 = "polygeist.subindex"(%arg1, %71) : (memref<?x1xi16>, index) -> memref<?x1xi16>
              %73 = "polygeist.memref2pointer"(%72) : (memref<?x1xi16>) -> !llvm.ptr
              %74 = llvm.load %73 : !llvm.ptr -> f32
              llvm.store %74, %39 : f32, !llvm.ptr
              %75 = llvm.getelementptr %73[1] : (!llvm.ptr) -> !llvm.ptr, f32
              %76 = llvm.load %75 : !llvm.ptr -> f32
              llvm.store %76, %40 : f32, !llvm.ptr
              %77 = arith.addi %70, %37 : index
              %78 = arith.index_cast %77 : index to i64
              %79 = llvm.getelementptr %11[%78] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %80 = llvm.load %79 : !llvm.ptr -> i8
              llvm.store %80, %41 : i8, !llvm.ptr
              %81 = llvm.getelementptr %79[1] : (!llvm.ptr) -> !llvm.ptr, i8
              %82 = llvm.load %81 : !llvm.ptr -> i8
              llvm.store %82, %42 : i8, !llvm.ptr
              %83 = llvm.getelementptr %79[2] : (!llvm.ptr) -> !llvm.ptr, i8
              %84 = llvm.load %83 : !llvm.ptr -> i8
              llvm.store %84, %43 : i8, !llvm.ptr
              %85 = llvm.getelementptr %79[3] : (!llvm.ptr) -> !llvm.ptr, i8
              %86 = llvm.load %85 : !llvm.ptr -> i8
              llvm.store %86, %44 : i8, !llvm.ptr
              affine.for %arg22 = 0 to 4 {
                %87 = affine.load %alloca_5[%arg22] : memref<4xi8>
                %88 = arith.extsi %87 : i8 to i32
                %89 = arith.cmpi ne, %88, %c1_i32 : i32
                scf.if %89 {
                  %90 = arith.addi %arg18, %arg22 : index
                  memref.store %10, %alloca_7[%arg14, %90] : memref<1x32xf32>
                } else {
                  %90 = arith.addi %arg18, %arg22 : index
                  memref.store %cst_1, %alloca_7[%arg14, %90] : memref<1x32xf32>
                }
              }
              affine.yield %69 : i32
            } else {
              affine.for %arg22 = 0 to 4 {
                %69 = func.call @__builtin_huge_valf() : () -> f32
                %70 = arith.negf %69 : f32
                %71 = arith.addi %arg18, %arg22 : index
                memref.store %70, %alloca_7[%arg14, %71] : memref<1x32xf32>
              }
              affine.yield %arg21 : i32
            }
            affine.yield %66, %67, %68 : i32, i32, i32
          }
          scf.yield %61#0, %61#1, %61#2 : i32, i32, i32
        }
        %46 = affine.load %alloca_7[0, 0] : memref<1x32xf32>
        affine.store %46, %alloca_4[0] : memref<1xf32>
        %47 = "polygeist.subindex"(%alloca_4, %c0) : (memref<1xf32>, index) -> memref<?xf32>
        %48 = "polygeist.subindex"(%alloca_7, %c0) : (memref<1x32xf32>, index) -> memref<32xf32>
        affine.for %arg14 = 1 to 32 {
          %59 = affine.load %alloca_4[0] : memref<1xf32>
          %60 = affine.load %alloca_7[0, %arg14] : memref<1x32xf32>
          %61 = arith.cmpf ogt, %59, %60 : f32
          %62 = scf.if %61 -> (memref<?xf32>) {
            scf.yield %47 : memref<?xf32>
          } else {
            %64 = "polygeist.subindex"(%48, %arg14) : (memref<32xf32>, index) -> memref<?xf32>
            scf.yield %64 : memref<?xf32>
          }
          %63 = affine.load %62[0] : memref<?xf32>
          affine.store %63, %alloca_4[0] : memref<1xf32>
        }
        %49 = scf.while (%arg14 = %c16_i32) : (i32) -> i32 {
          %59 = arith.cmpi sgt, %arg14, %c0_i32 : i32
          scf.condition(%59) %arg14 : i32
        } do {
        ^bb0(%arg14: i32):
          %59 = affine.load %alloca_4[0] : memref<1xf32>
          %60 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %59, %arg14, %c31_i32) : (i32, f32, i32, i32) -> f32
          %61 = affine.load %alloca_4[0] : memref<1xf32>
          %62 = arith.cmpf olt, %61, %60 : f32
          %63 = arith.select %62, %60, %61 : f32
          affine.store %63, %alloca_4[0] : memref<1xf32>
          %64 = arith.divsi %arg14, %c2_i32 : i32
          scf.yield %64 : i32
        }
        %50 = affine.load %alloca_4[0] : memref<1xf32>
        %51 = arith.cmpf oeq, %50, %cst_1 : f32
        %52 = arith.select %51, %cst_0, %cst : f32
        affine.store %52, %alloca_3[0] : memref<1xf32>
        affine.store %cst_0, %alloca_2[] : memref<f32>
        affine.for %arg14 = 0 to 32 {
          %59 = affine.load %alloca_7[0, %arg14] : memref<1x32xf32>
          %60 = arith.subf %59, %50 : f32
          %61 = math.exp %60 : f32
          affine.store %61, %alloca_7[0, %arg14] : memref<1x32xf32>
          %62 = affine.load %alloca_2[] : memref<f32>
          %63 = arith.addf %62, %61 : f32
          affine.store %63, %alloca_2[] : memref<f32>
        }
        %53 = scf.while (%arg14 = %c16_i32) : (i32) -> i32 {
          %59 = arith.cmpi sgt, %arg14, %c0_i32 : i32
          scf.condition(%59) %arg14 : i32
        } do {
        ^bb0(%arg14: i32):
          %59 = affine.load %alloca_2[] : memref<f32>
          %60 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %59, %arg14, %c31_i32) : (i32, f32, i32, i32) -> f32
          %61 = arith.addf %59, %60 : f32
          affine.store %61, %alloca_2[] : memref<f32>
          %62 = arith.divsi %arg14, %c2_i32 : i32
          scf.yield %62 : i32
        }
        %54 = "polygeist.memref2pointer"(%alloca) : (memref<4x1xi16>) -> !llvm.ptr
        %55 = llvm.getelementptr %54[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %56 = affine.load %alloca_8[] : memref<i16>
        %57 = affine.load %alloca_9[] : memref<i16>
        %58 = scf.for %arg14 = %c0 to %38 step %c1 iter_args(%arg15 = %7) -> (i32) {
          %59 = arith.index_cast %arg14 : index to i32
          %60 = arith.muli %59, %arg5 : i32
          %61 = arith.index_cast %60 : i32 to index
          %62:4 = affine.for %arg16 = 0 to 32 step 4 iter_args(%arg17 = %arg15, %arg18 = %arg15, %arg19 = %true, %arg20 = %true) -> (i32, i32, i1, i1) {
            %63 = arith.index_cast %arg16 : index to i32
            %64 = arith.muli %63, %c32_i32 : i32
            %65 = arith.addi %32, %64 : i32
            %66 = arith.cmpi slt, %65, %arg5 : i32
            %67 = arith.andi %arg19, %66 : i1
            %68 = arith.select %67, %c4_i32, %arg18 : i32
            %69 = arith.andi %arg20, %67 : i1
            %70 = arith.select %arg20, %68, %arg17 : i32
            %71 = arith.select %arg20, %68, %arg18 : i32
            %72 = arith.xori %arg20, %true : i1
            %73 = arith.andi %72, %arg19 : i1
            %74 = arith.ori %69, %73 : i1
            scf.if %69 {
              %75 = memref.load %alloca_3[%arg14] : memref<1xf32>
              %76 = arith.cmpf une, %75, %cst_0 : f32
              affine.for %arg21 = 0 to 4 {
                scf.if %76 {
                  affine.store %56, %alloca[%arg21, 0] : memref<4x1xi16>
                } else {
                  affine.store %57, %alloca[%arg21, 0] : memref<4x1xi16>
                }
              }
              %77 = arith.index_cast %64 : i32 to index
              %78 = arith.addi %77, %61 : index
              %79 = arith.addi %78, %34 : index
              %80 = "polygeist.subindex"(%arg0, %79) : (memref<?x1xi16>, index) -> memref<?x1xi16>
              %81 = "polygeist.memref2pointer"(%80) : (memref<?x1xi16>) -> !llvm.ptr
              %82 = llvm.load %54 : !llvm.ptr -> f32
              llvm.store %82, %81 : f32, !llvm.ptr
              %83 = llvm.load %55 : !llvm.ptr -> f32
              %84 = llvm.getelementptr %81[1] : (!llvm.ptr) -> !llvm.ptr, f32
              llvm.store %83, %84 : f32, !llvm.ptr
            }
            affine.yield %70, %71, %74, %69 : i32, i32, i1, i1
          }
          scf.yield %62#0 : i32
        }
      }
    }
    return
  }
  func.func private @__builtin_huge_valf() -> f32 attributes {llvm.linkage = #llvm.linkage<external>}
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
