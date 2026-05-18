#map = affine_map<(d0, d1)[s0] -> ((d0 * -2 - d1 * 512 + s0 + 131071) floordiv 131072)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_dropout_fused_vec2_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xi8>, %arg3: i32, %arg4: f32, %arg5: i64, %arg6: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c131072 = arith.constant 131072 : index
    %c256_i32 = arith.constant 256 : i32
    %false = arith.constant false
    %true = arith.constant true
    %c3_i64 = arith.constant 3 : i64
    %c4_i64 = arith.constant 4 : i64
    %c1_i64 = arith.constant 1 : i64
    %c-4_i32 = arith.constant -4 : i32
    %c3_i32 = arith.constant 3 : i32
    %c1_i32 = arith.constant 1 : i32
    %c-766435501_i32 = arith.constant -766435501 : i32
    %c-845247145_i32 = arith.constant -845247145 : i32
    %c-1150833019_i32 = arith.constant -1150833019 : i32
    %c-1640531527_i32 = arith.constant -1640531527 : i32
    %c1013904242_i32 = arith.constant 1013904242 : i32
    %c1993301258_i32 = arith.constant 1993301258 : i32
    %c-626627285_i32 = arith.constant -626627285 : i32
    %c842468239_i32 = arith.constant 842468239 : i32
    %c2027808484_i32 = arith.constant 2027808484 : i32
    %c-308364780_i32 = arith.constant -308364780 : i32
    %c387276957_i32 = arith.constant 387276957 : i32
    %c-1459197799_i32 = arith.constant -1459197799 : i32
    %c-1253254570_i32 = arith.constant -1253254570 : i32
    %c1684936478_i32 = arith.constant 1684936478 : i32
    %c1401181199_i32 = arith.constant 1401181199 : i32
    %c534103459_i32 = arith.constant 534103459 : i32
    %c-239350328_i32 = arith.constant -239350328 : i32
    %c-616729560_i32 = arith.constant -616729560 : i32
    %c-1879881855_i32 = arith.constant -1879881855 : i32
    %c-1767562579_i32 = arith.constant -1767562579 : i32
    %c32_i64 = arith.constant 32 : i64
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 0.000000e+00 : f64
    %cst_1 = arith.constant 1.000000e+00 : f32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i8 = arith.constant 0 : i8
    %c4 = arith.constant 4 : index
    %cst_2 = arith.constant 2.32830644E-10 : f32
    %cst_3 = arith.constant 1.16415322E-10 : f32
    %c0 = arith.constant 0 : index
    %alloca = memref.alloca() : memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>>
    %cast = memref.cast %alloca : memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>> to memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>
    %alloca_4 = memref.alloca() : memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>>
    %cast_5 = memref.cast %alloca_4 : memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>> to memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>
    call @_ZNSt4pairImmEC1ImmTnNSt9enable_ifIXsr6__and_ISt37__is_implicitly_default_constructibleIT_ES3_IT0_EEE5valueEbE4typeELb1EEEv(%cast_5) : (memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>) -> ()
    %0 = "polygeist.memref2pointer"(%alloca_4) : (memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>>) -> !llvm.ptr
    %1 = llvm.getelementptr %0[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
    llvm.store %arg5, %1 : i64, !llvm.ptr
    %2 = llvm.getelementptr %0[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
    llvm.store %arg6, %2 : i64, !llvm.ptr
    call @_ZNSt4pairImmEC1ERKS0_(%cast, %cast_5) : (memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>, memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>) -> ()
    %3 = affine.load %alloca[0] : memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>>
    %4 = arith.divf %cst_1, %arg4 : f32
    %5 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %6 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %7 = "polygeist.memref2pointer"(%arg2) : (memref<?xi8>) -> !llvm.ptr
    %8 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg7) = (0) to (256) {
      "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %9 = arith.index_cast %arg7 : index to i32
      %10 = arith.muli %9, %c256_i32 : i32
      affine.parallel (%arg8) = (0) to (256) {
        "polygeist.noop"(%arg8, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_6 = memref.alloca() : memref<1x4xi32>
        %alloca_7 = memref.alloca() : memref<1x4xi32>
        %alloca_8 = memref.alloca() : memref<1x4xi32>
        %alloca_9 = memref.alloca() : memref<2xi8>
        %alloca_10 = memref.alloca() : memref<2xf32>
        %alloca_11 = memref.alloca() : memref<1x4xf32>
        %alloca_12 = memref.alloca() : memref<2xf32>
        %alloca_13 = memref.alloca() : memref<1x!llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>>
        %alloca_14 = memref.alloca() : memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>>
        %alloca_15 = memref.alloca() : memref<1x4xi32>
        affine.store %3, %alloca_14[0] : memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>>
        %11 = arith.index_cast %arg8 : index to i32
        %12 = arith.addi %10, %11 : i32
        %13 = "polygeist.memref2pointer"(%alloca_14) : (memref<1x!llvm.struct<(struct<(i8)>, i64, i64)>>) -> !llvm.ptr
        %14 = llvm.getelementptr %13[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
        %15 = llvm.load %14 : !llvm.ptr -> i64
        %16 = arith.extsi %12 : i32 to i64
        %17 = llvm.getelementptr %13[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
        %18 = llvm.load %17 : !llvm.ptr -> i64
        %19 = "polygeist.memref2pointer"(%alloca_13) : (memref<1x!llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>>) -> !llvm.ptr
        llvm.store %c0_i32, %19 : i32, !llvm.ptr
        %20 = llvm.getelementptr %19[1] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %c0_i32, %20 : i32, !llvm.ptr
        %21 = llvm.getelementptr %19[2] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %c0_i32, %21 : i32, !llvm.ptr
        %22 = llvm.getelementptr %19[3] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %c0_i32, %22 : i32, !llvm.ptr
        %23 = llvm.getelementptr %19[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>
        %24 = arith.trunci %15 : i64 to i32
        llvm.store %24, %23 : i32, !llvm.ptr
        %25 = arith.shrui %15, %c32_i64 : i64
        %26 = arith.trunci %25 : i64 to i32
        %27 = llvm.getelementptr %23[1] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %26, %27 : i32, !llvm.ptr
        %28 = llvm.getelementptr %19[0, 3] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>
        llvm.store %c0_i32, %28 : i32, !llvm.ptr
        %29 = llvm.getelementptr %19[0, 4] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>
        llvm.store %c0_i32, %29 : i32, !llvm.ptr
        %30 = llvm.getelementptr %19[0, 5] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>
        llvm.store %c0_i32, %30 : i32, !llvm.ptr
        %31 = llvm.getelementptr %19[0, 6] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>
        llvm.store %cst, %31 : f32, !llvm.ptr
        %32 = llvm.getelementptr %19[0, 7] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>
        llvm.store %cst_0, %32 : f64, !llvm.ptr
        %33 = arith.shrui %16, %c32_i64 : i64
        %34 = arith.trunci %33 : i64 to i32
        %35 = llvm.load %21 : !llvm.ptr -> i32
        %36 = arith.addi %35, %12 : i32
        llvm.store %36, %21 : i32, !llvm.ptr
        %37 = llvm.load %21 : !llvm.ptr -> i32
        %38 = arith.cmpi ult, %37, %12 : i32
        %39 = scf.if %38 -> (i32) {
          %240 = arith.addi %34, %c1_i32 : i32
          scf.yield %240 : i32
        } else {
          scf.yield %34 : i32
        }
        %40 = llvm.load %22 : !llvm.ptr -> i32
        %41 = arith.addi %40, %39 : i32
        llvm.store %41, %22 : i32, !llvm.ptr
        %42 = llvm.getelementptr %19[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"opaque@polygeist@mlir@struct.curandStatePhilox4_32_10", (struct<(i32, i32, i32, i32)>, struct<(i32, i32, i32, i32)>, struct<(i32, i32)>, i32, i32, i32, f32, f64)>
        %43 = llvm.load %19 : !llvm.ptr -> i32
        %44 = llvm.load %20 : !llvm.ptr -> i32
        %45 = llvm.load %21 : !llvm.ptr -> i32
        %46 = llvm.load %22 : !llvm.ptr -> i32
        %47 = llvm.load %23 : !llvm.ptr -> i32
        %48 = llvm.load %27 : !llvm.ptr -> i32
        %low, %high = arith.mului_extended %43, %c-766435501_i32 : i32
        %49 = arith.muli %43, %c-766435501_i32 : i32
        %low_16, %high_17 = arith.mului_extended %45, %c-845247145_i32 : i32
        %50 = arith.muli %45, %c-845247145_i32 : i32
        %51 = arith.xori %high_17, %44 : i32
        %52 = arith.xori %51, %47 : i32
        %53 = arith.xori %high, %46 : i32
        %54 = arith.xori %53, %48 : i32
        %55 = arith.addi %47, %c-1640531527_i32 : i32
        %56 = arith.addi %48, %c-1150833019_i32 : i32
        %low_18, %high_19 = arith.mului_extended %52, %c-766435501_i32 : i32
        %57 = arith.muli %52, %c-766435501_i32 : i32
        %low_20, %high_21 = arith.mului_extended %54, %c-845247145_i32 : i32
        %58 = arith.muli %54, %c-845247145_i32 : i32
        %59 = arith.xori %high_21, %50 : i32
        %60 = arith.xori %59, %55 : i32
        %61 = arith.xori %high_19, %49 : i32
        %62 = arith.xori %61, %56 : i32
        %63 = arith.addi %47, %c1013904242_i32 : i32
        %64 = arith.addi %48, %c1993301258_i32 : i32
        %low_22, %high_23 = arith.mului_extended %60, %c-766435501_i32 : i32
        %65 = arith.muli %60, %c-766435501_i32 : i32
        %low_24, %high_25 = arith.mului_extended %62, %c-845247145_i32 : i32
        %66 = arith.muli %62, %c-845247145_i32 : i32
        %67 = arith.xori %high_25, %58 : i32
        %68 = arith.xori %67, %63 : i32
        %69 = arith.xori %high_23, %57 : i32
        %70 = arith.xori %69, %64 : i32
        %71 = arith.addi %47, %c-626627285_i32 : i32
        %72 = arith.addi %48, %c842468239_i32 : i32
        %low_26, %high_27 = arith.mului_extended %68, %c-766435501_i32 : i32
        %73 = arith.muli %68, %c-766435501_i32 : i32
        %low_28, %high_29 = arith.mului_extended %70, %c-845247145_i32 : i32
        %74 = arith.muli %70, %c-845247145_i32 : i32
        %75 = arith.xori %high_29, %66 : i32
        %76 = arith.xori %75, %71 : i32
        %77 = arith.xori %high_27, %65 : i32
        %78 = arith.xori %77, %72 : i32
        %79 = arith.addi %47, %c2027808484_i32 : i32
        %80 = arith.addi %48, %c-308364780_i32 : i32
        %low_30, %high_31 = arith.mului_extended %76, %c-766435501_i32 : i32
        %81 = arith.muli %76, %c-766435501_i32 : i32
        %low_32, %high_33 = arith.mului_extended %78, %c-845247145_i32 : i32
        %82 = arith.muli %78, %c-845247145_i32 : i32
        %83 = arith.xori %high_33, %74 : i32
        %84 = arith.xori %83, %79 : i32
        %85 = arith.xori %high_31, %73 : i32
        %86 = arith.xori %85, %80 : i32
        %87 = arith.addi %47, %c387276957_i32 : i32
        %88 = arith.addi %48, %c-1459197799_i32 : i32
        %low_34, %high_35 = arith.mului_extended %84, %c-766435501_i32 : i32
        %89 = arith.muli %84, %c-766435501_i32 : i32
        %low_36, %high_37 = arith.mului_extended %86, %c-845247145_i32 : i32
        %90 = arith.muli %86, %c-845247145_i32 : i32
        %91 = arith.xori %high_37, %82 : i32
        %92 = arith.xori %91, %87 : i32
        %93 = arith.xori %high_35, %81 : i32
        %94 = arith.xori %93, %88 : i32
        %95 = arith.addi %47, %c-1253254570_i32 : i32
        %96 = arith.addi %48, %c1684936478_i32 : i32
        %low_38, %high_39 = arith.mului_extended %92, %c-766435501_i32 : i32
        %97 = arith.muli %92, %c-766435501_i32 : i32
        %low_40, %high_41 = arith.mului_extended %94, %c-845247145_i32 : i32
        %98 = arith.muli %94, %c-845247145_i32 : i32
        %99 = arith.xori %high_41, %90 : i32
        %100 = arith.xori %99, %95 : i32
        %101 = arith.xori %high_39, %89 : i32
        %102 = arith.xori %101, %96 : i32
        %103 = arith.addi %47, %c1401181199_i32 : i32
        %104 = arith.addi %48, %c534103459_i32 : i32
        %low_42, %high_43 = arith.mului_extended %100, %c-766435501_i32 : i32
        %105 = arith.muli %100, %c-766435501_i32 : i32
        %low_44, %high_45 = arith.mului_extended %102, %c-845247145_i32 : i32
        %106 = arith.muli %102, %c-845247145_i32 : i32
        %107 = arith.xori %high_45, %98 : i32
        %108 = arith.xori %107, %103 : i32
        %109 = arith.xori %high_43, %97 : i32
        %110 = arith.xori %109, %104 : i32
        %111 = arith.addi %47, %c-239350328_i32 : i32
        %112 = arith.addi %48, %c-616729560_i32 : i32
        %low_46, %high_47 = arith.mului_extended %108, %c-766435501_i32 : i32
        %113 = arith.muli %108, %c-766435501_i32 : i32
        %low_48, %high_49 = arith.mului_extended %110, %c-845247145_i32 : i32
        %114 = arith.muli %110, %c-845247145_i32 : i32
        %115 = arith.xori %high_49, %106 : i32
        %116 = arith.xori %115, %111 : i32
        %117 = arith.xori %high_47, %105 : i32
        %118 = arith.xori %117, %112 : i32
        %119 = arith.addi %47, %c-1879881855_i32 : i32
        %120 = arith.addi %48, %c-1767562579_i32 : i32
        %low_50, %high_51 = arith.mului_extended %116, %c-766435501_i32 : i32
        %121 = arith.muli %116, %c-766435501_i32 : i32
        %low_52, %high_53 = arith.mului_extended %118, %c-845247145_i32 : i32
        %122 = arith.muli %118, %c-845247145_i32 : i32
        %123 = arith.xori %high_53, %114 : i32
        %124 = arith.xori %123, %119 : i32
        %125 = arith.xori %high_51, %113 : i32
        %126 = arith.xori %125, %120 : i32
        llvm.store %124, %42 : i32, !llvm.ptr
        %127 = llvm.getelementptr %42[1] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %122, %127 : i32, !llvm.ptr
        %128 = llvm.getelementptr %42[2] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %126, %128 : i32, !llvm.ptr
        %129 = llvm.getelementptr %42[3] : (!llvm.ptr) -> !llvm.ptr, i32
        llvm.store %121, %129 : i32, !llvm.ptr
        %130 = arith.andi %18, %c3_i64 : i64
        %131 = llvm.load %28 : !llvm.ptr -> i32
        %132 = arith.trunci %130 : i64 to i32
        %133 = arith.addi %131, %132 : i32
        llvm.store %133, %28 : i32, !llvm.ptr
        %134 = arith.divui %18, %c4_i64 : i64
        %135 = llvm.load %28 : !llvm.ptr -> i32
        %136 = arith.cmpi ugt, %135, %c3_i32 : i32
        %137 = scf.if %136 -> (i64) {
          %240 = arith.addi %134, %c1_i64 : i64
          %241 = llvm.load %28 : !llvm.ptr -> i32
          %242 = arith.addi %241, %c-4_i32 : i32
          llvm.store %242, %28 : i32, !llvm.ptr
          scf.yield %240 : i64
        } else {
          scf.yield %134 : i64
        }
        %138 = arith.trunci %137 : i64 to i32
        %139 = arith.shrui %137, %c32_i64 : i64
        %140 = arith.trunci %139 : i64 to i32
        %141 = llvm.load %19 : !llvm.ptr -> i32
        %142 = arith.addi %141, %138 : i32
        llvm.store %142, %19 : i32, !llvm.ptr
        %143 = llvm.load %19 : !llvm.ptr -> i32
        %144 = arith.cmpi ult, %143, %138 : i32
        %145 = scf.if %144 -> (i32) {
          %240 = arith.addi %140, %c1_i32 : i32
          scf.yield %240 : i32
        } else {
          scf.yield %140 : i32
        }
        %146 = llvm.load %20 : !llvm.ptr -> i32
        %147 = arith.addi %146, %145 : i32
        llvm.store %147, %20 : i32, !llvm.ptr
        %148 = llvm.load %20 : !llvm.ptr -> i32
        %149 = arith.cmpi ugt, %145, %148 : i32
        scf.if %149 {
          %240 = llvm.load %21 : !llvm.ptr -> i32
          %241 = arith.addi %240, %c1_i32 : i32
          llvm.store %241, %21 : i32, !llvm.ptr
          %242 = llvm.load %21 : !llvm.ptr -> i32
          %243 = arith.cmpi eq, %242, %c0_i32 : i32
          scf.if %243 {
            %244 = llvm.load %22 : !llvm.ptr -> i32
            %245 = arith.addi %244, %c1_i32 : i32
            llvm.store %245, %22 : i32, !llvm.ptr
          }
        }
        %150 = llvm.load %19 : !llvm.ptr -> i32
        %151 = llvm.load %20 : !llvm.ptr -> i32
        %152 = llvm.load %21 : !llvm.ptr -> i32
        %153 = llvm.load %22 : !llvm.ptr -> i32
        %154 = llvm.load %23 : !llvm.ptr -> i32
        %155 = llvm.load %27 : !llvm.ptr -> i32
        %low_54, %high_55 = arith.mului_extended %150, %c-766435501_i32 : i32
        %156 = arith.muli %150, %c-766435501_i32 : i32
        %low_56, %high_57 = arith.mului_extended %152, %c-845247145_i32 : i32
        %157 = arith.muli %152, %c-845247145_i32 : i32
        %158 = arith.xori %high_57, %151 : i32
        %159 = arith.xori %158, %154 : i32
        %160 = arith.xori %high_55, %153 : i32
        %161 = arith.xori %160, %155 : i32
        %162 = arith.addi %154, %c-1640531527_i32 : i32
        %163 = arith.addi %155, %c-1150833019_i32 : i32
        %low_58, %high_59 = arith.mului_extended %159, %c-766435501_i32 : i32
        %164 = arith.muli %159, %c-766435501_i32 : i32
        %low_60, %high_61 = arith.mului_extended %161, %c-845247145_i32 : i32
        %165 = arith.muli %161, %c-845247145_i32 : i32
        %166 = arith.xori %high_61, %157 : i32
        %167 = arith.xori %166, %162 : i32
        %168 = arith.xori %high_59, %156 : i32
        %169 = arith.xori %168, %163 : i32
        %170 = arith.addi %154, %c1013904242_i32 : i32
        %171 = arith.addi %155, %c1993301258_i32 : i32
        %low_62, %high_63 = arith.mului_extended %167, %c-766435501_i32 : i32
        %172 = arith.muli %167, %c-766435501_i32 : i32
        %low_64, %high_65 = arith.mului_extended %169, %c-845247145_i32 : i32
        %173 = arith.muli %169, %c-845247145_i32 : i32
        %174 = arith.xori %high_65, %165 : i32
        %175 = arith.xori %174, %170 : i32
        %176 = arith.xori %high_63, %164 : i32
        %177 = arith.xori %176, %171 : i32
        %178 = arith.addi %154, %c-626627285_i32 : i32
        %179 = arith.addi %155, %c842468239_i32 : i32
        %low_66, %high_67 = arith.mului_extended %175, %c-766435501_i32 : i32
        %180 = arith.muli %175, %c-766435501_i32 : i32
        %low_68, %high_69 = arith.mului_extended %177, %c-845247145_i32 : i32
        %181 = arith.muli %177, %c-845247145_i32 : i32
        %182 = arith.xori %high_69, %173 : i32
        %183 = arith.xori %182, %178 : i32
        %184 = arith.xori %high_67, %172 : i32
        %185 = arith.xori %184, %179 : i32
        %186 = arith.addi %154, %c2027808484_i32 : i32
        %187 = arith.addi %155, %c-308364780_i32 : i32
        %low_70, %high_71 = arith.mului_extended %183, %c-766435501_i32 : i32
        %188 = arith.muli %183, %c-766435501_i32 : i32
        %low_72, %high_73 = arith.mului_extended %185, %c-845247145_i32 : i32
        %189 = arith.muli %185, %c-845247145_i32 : i32
        %190 = arith.xori %high_73, %181 : i32
        %191 = arith.xori %190, %186 : i32
        %192 = arith.xori %high_71, %180 : i32
        %193 = arith.xori %192, %187 : i32
        %194 = arith.addi %154, %c387276957_i32 : i32
        %195 = arith.addi %155, %c-1459197799_i32 : i32
        %low_74, %high_75 = arith.mului_extended %191, %c-766435501_i32 : i32
        %196 = arith.muli %191, %c-766435501_i32 : i32
        %low_76, %high_77 = arith.mului_extended %193, %c-845247145_i32 : i32
        %197 = arith.muli %193, %c-845247145_i32 : i32
        %198 = arith.xori %high_77, %189 : i32
        %199 = arith.xori %198, %194 : i32
        %200 = arith.xori %high_75, %188 : i32
        %201 = arith.xori %200, %195 : i32
        %202 = arith.addi %154, %c-1253254570_i32 : i32
        %203 = arith.addi %155, %c1684936478_i32 : i32
        %low_78, %high_79 = arith.mului_extended %199, %c-766435501_i32 : i32
        %204 = arith.muli %199, %c-766435501_i32 : i32
        %low_80, %high_81 = arith.mului_extended %201, %c-845247145_i32 : i32
        %205 = arith.muli %201, %c-845247145_i32 : i32
        %206 = arith.xori %high_81, %197 : i32
        %207 = arith.xori %206, %202 : i32
        %208 = arith.xori %high_79, %196 : i32
        %209 = arith.xori %208, %203 : i32
        %210 = arith.addi %154, %c1401181199_i32 : i32
        %211 = arith.addi %155, %c534103459_i32 : i32
        %low_82, %high_83 = arith.mului_extended %207, %c-766435501_i32 : i32
        %212 = arith.muli %207, %c-766435501_i32 : i32
        %low_84, %high_85 = arith.mului_extended %209, %c-845247145_i32 : i32
        %213 = arith.muli %209, %c-845247145_i32 : i32
        %214 = arith.xori %high_85, %205 : i32
        %215 = arith.xori %214, %210 : i32
        %216 = arith.xori %high_83, %204 : i32
        %217 = arith.xori %216, %211 : i32
        %218 = arith.addi %154, %c-239350328_i32 : i32
        %219 = arith.addi %155, %c-616729560_i32 : i32
        %low_86, %high_87 = arith.mului_extended %215, %c-766435501_i32 : i32
        %220 = arith.muli %215, %c-766435501_i32 : i32
        %low_88, %high_89 = arith.mului_extended %217, %c-845247145_i32 : i32
        %221 = arith.muli %217, %c-845247145_i32 : i32
        %222 = arith.xori %high_89, %213 : i32
        %223 = arith.xori %222, %218 : i32
        %224 = arith.xori %high_87, %212 : i32
        %225 = arith.xori %224, %219 : i32
        %226 = arith.addi %154, %c-1879881855_i32 : i32
        %227 = arith.addi %155, %c-1767562579_i32 : i32
        %low_90, %high_91 = arith.mului_extended %223, %c-766435501_i32 : i32
        %228 = arith.muli %223, %c-766435501_i32 : i32
        %low_92, %high_93 = arith.mului_extended %225, %c-845247145_i32 : i32
        %229 = arith.muli %225, %c-845247145_i32 : i32
        %230 = arith.xori %high_93, %221 : i32
        %231 = arith.xori %230, %226 : i32
        %232 = arith.xori %high_91, %220 : i32
        %233 = arith.xori %232, %227 : i32
        llvm.store %231, %42 : i32, !llvm.ptr
        llvm.store %229, %127 : i32, !llvm.ptr
        llvm.store %233, %128 : i32, !llvm.ptr
        llvm.store %228, %129 : i32, !llvm.ptr
        %234 = arith.muli %12, %c2_i32 : i32
        %235 = "polygeist.memref2pointer"(%alloca_12) : (memref<2xf32>) -> !llvm.ptr
        %236 = "polygeist.memref2pointer"(%alloca_10) : (memref<2xf32>) -> !llvm.ptr
        %237 = "polygeist.memref2pointer"(%alloca_9) : (memref<2xi8>) -> !llvm.ptr
        %238 = arith.index_cast %234 : i32 to index
        %cast_94 = memref.cast %alloca_6 : memref<1x4xi32> to memref<?x4xi32>
        %cast_95 = memref.cast %alloca_7 : memref<1x4xi32> to memref<?x4xi32>
        %239 = affine.for %arg9 = 0 to #map(%arg8, %arg7)[%8] iter_args(%arg10 = %c0_i8) -> (i8) {
          %240 = arith.muli %arg9, %c131072 : index
          %241 = arith.addi %238, %240 : index
          %242 = arith.extui %arg10 : i8 to i32
          %243 = arith.cmpi eq, %242, %c0_i32 : i32
          %244:3 = scf.if %243 -> (i8, f32, f32) {
            memref.alloca_scope  {
              scf.execute_region {
                %273 = llvm.load %42 : !llvm.ptr -> i32
                %274 = llvm.load %127 : !llvm.ptr -> i32
                %275 = llvm.load %128 : !llvm.ptr -> i32
                %276 = llvm.load %129 : !llvm.ptr -> i32
                %277 = llvm.load %19 : !llvm.ptr -> i32
                %278 = arith.addi %277, %c1_i32 : i32
                llvm.store %278, %19 : i32, !llvm.ptr
                %279 = llvm.load %19 : !llvm.ptr -> i32
                %280 = arith.cmpi eq, %279, %c0_i32 : i32
                scf.if %280 {
                  %385 = llvm.load %20 : !llvm.ptr -> i32
                  %386 = arith.addi %385, %c1_i32 : i32
                  llvm.store %386, %20 : i32, !llvm.ptr
                  %387 = llvm.load %20 : !llvm.ptr -> i32
                  %388 = arith.cmpi eq, %387, %c0_i32 : i32
                  scf.if %388 {
                    %389 = llvm.load %21 : !llvm.ptr -> i32
                    %390 = arith.addi %389, %c1_i32 : i32
                    llvm.store %390, %21 : i32, !llvm.ptr
                    %391 = llvm.load %21 : !llvm.ptr -> i32
                    %392 = arith.cmpi eq, %391, %c0_i32 : i32
                    scf.if %392 {
                      %393 = llvm.load %22 : !llvm.ptr -> i32
                      %394 = arith.addi %393, %c1_i32 : i32
                      llvm.store %394, %22 : i32, !llvm.ptr
                    }
                  }
                }
                %281 = llvm.load %19 : !llvm.ptr -> i32
                %282 = llvm.load %20 : !llvm.ptr -> i32
                %283 = llvm.load %21 : !llvm.ptr -> i32
                %284 = llvm.load %22 : !llvm.ptr -> i32
                %285 = llvm.load %23 : !llvm.ptr -> i32
                %286 = llvm.load %27 : !llvm.ptr -> i32
                %low_96, %high_97 = arith.mului_extended %281, %c-766435501_i32 : i32
                %287 = arith.muli %281, %c-766435501_i32 : i32
                %low_98, %high_99 = arith.mului_extended %283, %c-845247145_i32 : i32
                %288 = arith.muli %283, %c-845247145_i32 : i32
                %289 = arith.xori %high_99, %282 : i32
                %290 = arith.xori %289, %285 : i32
                %291 = arith.xori %high_97, %284 : i32
                %292 = arith.xori %291, %286 : i32
                %293 = arith.addi %285, %c-1640531527_i32 : i32
                %294 = arith.addi %286, %c-1150833019_i32 : i32
                %low_100, %high_101 = arith.mului_extended %290, %c-766435501_i32 : i32
                %295 = arith.muli %290, %c-766435501_i32 : i32
                %low_102, %high_103 = arith.mului_extended %292, %c-845247145_i32 : i32
                %296 = arith.muli %292, %c-845247145_i32 : i32
                %297 = arith.xori %high_103, %288 : i32
                %298 = arith.xori %297, %293 : i32
                %299 = arith.xori %high_101, %287 : i32
                %300 = arith.xori %299, %294 : i32
                %301 = arith.addi %285, %c1013904242_i32 : i32
                %302 = arith.addi %286, %c1993301258_i32 : i32
                %low_104, %high_105 = arith.mului_extended %298, %c-766435501_i32 : i32
                %303 = arith.muli %298, %c-766435501_i32 : i32
                %low_106, %high_107 = arith.mului_extended %300, %c-845247145_i32 : i32
                %304 = arith.muli %300, %c-845247145_i32 : i32
                %305 = arith.xori %high_107, %296 : i32
                %306 = arith.xori %305, %301 : i32
                %307 = arith.xori %high_105, %295 : i32
                %308 = arith.xori %307, %302 : i32
                %309 = arith.addi %285, %c-626627285_i32 : i32
                %310 = arith.addi %286, %c842468239_i32 : i32
                %low_108, %high_109 = arith.mului_extended %306, %c-766435501_i32 : i32
                %311 = arith.muli %306, %c-766435501_i32 : i32
                %low_110, %high_111 = arith.mului_extended %308, %c-845247145_i32 : i32
                %312 = arith.muli %308, %c-845247145_i32 : i32
                %313 = arith.xori %high_111, %304 : i32
                %314 = arith.xori %313, %309 : i32
                %315 = arith.xori %high_109, %303 : i32
                %316 = arith.xori %315, %310 : i32
                %317 = arith.addi %285, %c2027808484_i32 : i32
                %318 = arith.addi %286, %c-308364780_i32 : i32
                %low_112, %high_113 = arith.mului_extended %314, %c-766435501_i32 : i32
                %319 = arith.muli %314, %c-766435501_i32 : i32
                %low_114, %high_115 = arith.mului_extended %316, %c-845247145_i32 : i32
                %320 = arith.muli %316, %c-845247145_i32 : i32
                %321 = arith.xori %high_115, %312 : i32
                %322 = arith.xori %321, %317 : i32
                %323 = arith.xori %high_113, %311 : i32
                %324 = arith.xori %323, %318 : i32
                %325 = arith.addi %285, %c387276957_i32 : i32
                %326 = arith.addi %286, %c-1459197799_i32 : i32
                %low_116, %high_117 = arith.mului_extended %322, %c-766435501_i32 : i32
                %327 = arith.muli %322, %c-766435501_i32 : i32
                %low_118, %high_119 = arith.mului_extended %324, %c-845247145_i32 : i32
                %328 = arith.muli %324, %c-845247145_i32 : i32
                %329 = arith.xori %high_119, %320 : i32
                %330 = arith.xori %329, %325 : i32
                %331 = arith.xori %high_117, %319 : i32
                %332 = arith.xori %331, %326 : i32
                %333 = arith.addi %285, %c-1253254570_i32 : i32
                %334 = arith.addi %286, %c1684936478_i32 : i32
                %low_120, %high_121 = arith.mului_extended %330, %c-766435501_i32 : i32
                %335 = arith.muli %330, %c-766435501_i32 : i32
                %low_122, %high_123 = arith.mului_extended %332, %c-845247145_i32 : i32
                %336 = arith.muli %332, %c-845247145_i32 : i32
                %337 = arith.xori %high_123, %328 : i32
                %338 = arith.xori %337, %333 : i32
                %339 = arith.xori %high_121, %327 : i32
                %340 = arith.xori %339, %334 : i32
                %341 = arith.addi %285, %c1401181199_i32 : i32
                %342 = arith.addi %286, %c534103459_i32 : i32
                %low_124, %high_125 = arith.mului_extended %338, %c-766435501_i32 : i32
                %343 = arith.muli %338, %c-766435501_i32 : i32
                %low_126, %high_127 = arith.mului_extended %340, %c-845247145_i32 : i32
                %344 = arith.muli %340, %c-845247145_i32 : i32
                %345 = arith.xori %high_127, %336 : i32
                %346 = arith.xori %345, %341 : i32
                %347 = arith.xori %high_125, %335 : i32
                %348 = arith.xori %347, %342 : i32
                %349 = arith.addi %285, %c-239350328_i32 : i32
                %350 = arith.addi %286, %c-616729560_i32 : i32
                %low_128, %high_129 = arith.mului_extended %346, %c-766435501_i32 : i32
                %351 = arith.muli %346, %c-766435501_i32 : i32
                %low_130, %high_131 = arith.mului_extended %348, %c-845247145_i32 : i32
                %352 = arith.muli %348, %c-845247145_i32 : i32
                %353 = arith.xori %high_131, %344 : i32
                %354 = arith.xori %353, %349 : i32
                %355 = arith.xori %high_129, %343 : i32
                %356 = arith.xori %355, %350 : i32
                %357 = arith.addi %285, %c-1879881855_i32 : i32
                %358 = arith.addi %286, %c-1767562579_i32 : i32
                %low_132, %high_133 = arith.mului_extended %354, %c-766435501_i32 : i32
                %359 = arith.muli %354, %c-766435501_i32 : i32
                %low_134, %high_135 = arith.mului_extended %356, %c-845247145_i32 : i32
                %360 = arith.muli %356, %c-845247145_i32 : i32
                %361 = arith.xori %high_135, %352 : i32
                %362 = arith.xori %361, %357 : i32
                %363 = arith.xori %high_133, %351 : i32
                %364 = arith.xori %363, %358 : i32
                llvm.store %362, %42 : i32, !llvm.ptr
                llvm.store %360, %127 : i32, !llvm.ptr
                llvm.store %364, %128 : i32, !llvm.ptr
                llvm.store %359, %129 : i32, !llvm.ptr
                %365 = llvm.load %28 : !llvm.ptr -> i32
                cf.switch %365 : i32, [
                  default: ^bb1(%cast_94, %alloca_6, %alloca_6, %alloca_6, %alloca_6 : memref<?x4xi32>, memref<1x4xi32>, memref<1x4xi32>, memref<1x4xi32>, memref<1x4xi32>),
                  0: ^bb1(%cast_95, %alloca_7, %alloca_7, %alloca_7, %alloca_7 : memref<?x4xi32>, memref<1x4xi32>, memref<1x4xi32>, memref<1x4xi32>, memref<1x4xi32>),
                  1: ^bb2(%true : i1),
                  2: ^bb3(%true : i1),
                  3: ^bb4(%true : i1)
                ]
              ^bb1(%366: memref<?x4xi32>, %367: memref<1x4xi32>, %368: memref<1x4xi32>, %369: memref<1x4xi32>, %370: memref<1x4xi32>):  // 2 preds: ^bb0, ^bb0
                affine.store %273, %366[0, 0] : memref<?x4xi32>
                affine.store %274, %366[0, 1] : memref<?x4xi32>
                affine.store %275, %366[0, 2] : memref<?x4xi32>
                affine.store %276, %366[0, 3] : memref<?x4xi32>
                %371 = affine.load %367[0, 0] : memref<1x4xi32>
                affine.store %371, %alloca_15[0, 0] : memref<1x4xi32>
                %372 = affine.load %368[0, 1] : memref<1x4xi32>
                affine.store %372, %alloca_15[0, 1] : memref<1x4xi32>
                %373 = affine.load %369[0, 2] : memref<1x4xi32>
                affine.store %373, %alloca_15[0, 2] : memref<1x4xi32>
                %374 = affine.load %370[0, 3] : memref<1x4xi32>
                affine.store %374, %alloca_15[0, 3] : memref<1x4xi32>
                cf.br ^bb5(%false : i1)
              ^bb2(%375: i1):  // pred: ^bb0
                affine.store %274, %alloca_8[0, 0] : memref<1x4xi32>
                affine.store %275, %alloca_8[0, 1] : memref<1x4xi32>
                affine.store %276, %alloca_8[0, 2] : memref<1x4xi32>
                %376 = llvm.load %42 : !llvm.ptr -> i32
                affine.store %376, %alloca_8[0, 3] : memref<1x4xi32>
                cf.br ^bb5(%375 : i1)
              ^bb3(%377: i1):  // pred: ^bb0
                affine.store %275, %alloca_8[0, 0] : memref<1x4xi32>
                affine.store %276, %alloca_8[0, 1] : memref<1x4xi32>
                %378 = llvm.load %42 : !llvm.ptr -> i32
                affine.store %378, %alloca_8[0, 2] : memref<1x4xi32>
                %379 = llvm.load %127 : !llvm.ptr -> i32
                affine.store %379, %alloca_8[0, 3] : memref<1x4xi32>
                cf.br ^bb5(%377 : i1)
              ^bb4(%380: i1):  // pred: ^bb0
                affine.store %276, %alloca_8[0, 0] : memref<1x4xi32>
                %381 = llvm.load %42 : !llvm.ptr -> i32
                affine.store %381, %alloca_8[0, 1] : memref<1x4xi32>
                %382 = llvm.load %127 : !llvm.ptr -> i32
                affine.store %382, %alloca_8[0, 2] : memref<1x4xi32>
                %383 = llvm.load %128 : !llvm.ptr -> i32
                affine.store %383, %alloca_8[0, 3] : memref<1x4xi32>
                cf.br ^bb5(%380 : i1)
              ^bb5(%384: i1):  // 4 preds: ^bb1, ^bb2, ^bb3, ^bb4
                scf.if %384 {
                  %385 = affine.load %alloca_8[0, 0] : memref<1x4xi32>
                  %386 = affine.load %alloca_8[0, 1] : memref<1x4xi32>
                  %387 = affine.load %alloca_8[0, 2] : memref<1x4xi32>
                  %388 = affine.load %alloca_8[0, 3] : memref<1x4xi32>
                  affine.store %385, %alloca_15[0, 0] : memref<1x4xi32>
                  affine.store %386, %alloca_15[0, 1] : memref<1x4xi32>
                  affine.store %387, %alloca_15[0, 2] : memref<1x4xi32>
                  affine.store %388, %alloca_15[0, 3] : memref<1x4xi32>
                }
                scf.yield
              }
            }
            %257 = affine.load %alloca_15[0, 0] : memref<1x4xi32>
            %258 = affine.load %alloca_15[0, 1] : memref<1x4xi32>
            %259 = affine.load %alloca_15[0, 2] : memref<1x4xi32>
            %260 = affine.load %alloca_15[0, 3] : memref<1x4xi32>
            %261 = arith.uitofp %257 : i32 to f32
            %262 = arith.mulf %261, %cst_2 : f32
            %263 = arith.addf %262, %cst_3 : f32
            %264 = arith.uitofp %258 : i32 to f32
            %265 = arith.mulf %264, %cst_2 : f32
            %266 = arith.addf %265, %cst_3 : f32
            %267 = arith.uitofp %259 : i32 to f32
            %268 = arith.mulf %267, %cst_2 : f32
            %269 = arith.addf %268, %cst_3 : f32
            %270 = arith.uitofp %260 : i32 to f32
            %271 = arith.mulf %270, %cst_2 : f32
            %272 = arith.addf %271, %cst_3 : f32
            affine.store %263, %alloca_11[0, 0] : memref<1x4xf32>
            affine.store %266, %alloca_11[0, 1] : memref<1x4xf32>
            affine.store %269, %alloca_11[0, 2] : memref<1x4xf32>
            affine.store %272, %alloca_11[0, 3] : memref<1x4xf32>
            scf.yield %arg10, %263, %266 : i8, f32, f32
          } else {
            %257 = affine.load %alloca_11[0, 2] : memref<1x4xf32>
            affine.store %257, %alloca_11[0, 0] : memref<1x4xf32>
            %258 = affine.load %alloca_11[0, 3] : memref<1x4xf32>
            affine.store %258, %alloca_11[0, 1] : memref<1x4xf32>
            %259 = arith.cmpi eq, %arg10, %c0_i8 : i8
            %260 = arith.extui %259 : i1 to i8
            scf.yield %260, %257, %258 : i8, f32, f32
          }
          %245 = arith.cmpf olt, %244#1, %arg4 : f32
          %246 = arith.extui %245 : i1 to i8
          %247 = arith.uitofp %246 : i8 to f32
          affine.store %247, %alloca_11[0, 0] : memref<1x4xf32>
          %248 = arith.cmpf olt, %244#2, %arg4 : f32
          %249 = arith.extui %248 : i1 to i8
          %250 = arith.uitofp %249 : i8 to f32
          affine.store %250, %alloca_11[0, 1] : memref<1x4xf32>
          %251 = arith.muli %241, %c4 : index
          %252 = arith.index_cast %251 : index to i64
          %253 = llvm.getelementptr %5[%252] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          affine.for %arg11 = 0 to 8 {
            %257 = arith.index_cast %arg11 : index to i32
            %258 = llvm.getelementptr %253[%257] : (!llvm.ptr, i32) -> !llvm.ptr, i8
            %259 = llvm.load %258 : !llvm.ptr -> i8
            %260 = llvm.getelementptr %235[%257] : (!llvm.ptr, i32) -> !llvm.ptr, i8
            llvm.store %259, %260 : i8, !llvm.ptr
          }
          affine.for %arg11 = 0 to 2 {
            %257 = affine.load %alloca_12[%arg11] : memref<2xf32>
            %258 = affine.load %alloca_11[0, %arg11] : memref<1x4xf32>
            %259 = arith.mulf %257, %258 : f32
            %260 = arith.mulf %259, %4 : f32
            affine.store %260, %alloca_10[%arg11] : memref<2xf32>
            %261 = arith.fptosi %258 : f32 to i8
            affine.store %261, %alloca_9[%arg11] : memref<2xi8>
          }
          %254 = llvm.getelementptr %6[%252] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          affine.for %arg11 = 0 to 8 {
            %257 = arith.index_cast %arg11 : index to i32
            %258 = llvm.getelementptr %236[%257] : (!llvm.ptr, i32) -> !llvm.ptr, i8
            %259 = llvm.load %258 : !llvm.ptr -> i8
            %260 = llvm.getelementptr %254[%257] : (!llvm.ptr, i32) -> !llvm.ptr, i8
            llvm.store %259, %260 : i8, !llvm.ptr
          }
          %255 = arith.index_cast %241 : index to i64
          %256 = llvm.getelementptr %7[%255] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          affine.for %arg11 = 0 to 2 {
            %257 = arith.index_cast %arg11 : index to i32
            %258 = llvm.getelementptr %237[%257] : (!llvm.ptr, i32) -> !llvm.ptr, i8
            %259 = llvm.load %258 : !llvm.ptr -> i8
            %260 = llvm.getelementptr %256[%257] : (!llvm.ptr, i32) -> !llvm.ptr, i8
            llvm.store %259, %260 : i8, !llvm.ptr
          }
          "polygeist.barrier"(%arg8, %c0, %c0) : (index, index, index) -> ()
          affine.yield %244#0 : i8
        }
      }
    }
    return
  }
  func.func private @_ZNSt4pairImmEC1ImmTnNSt9enable_ifIXsr6__and_ISt37__is_implicitly_default_constructibleIT_ES3_IT0_EEE5valueEbE4typeELb1EEEv(%arg0: memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>) attributes {llvm.linkage = #llvm.linkage<linkonce_odr>} {
    %c0_i64 = arith.constant 0 : i64
    %0 = "polygeist.memref2pointer"(%arg0) : (memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>) -> !llvm.ptr
    %1 = llvm.getelementptr %0[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
    llvm.store %c0_i64, %1 : i64, !llvm.ptr
    %2 = llvm.getelementptr %0[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
    llvm.store %c0_i64, %2 : i64, !llvm.ptr
    return
  }
  func.func private @_ZNSt4pairImmEC1ERKS0_(%arg0: memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>, %arg1: memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>) attributes {llvm.linkage = #llvm.linkage<linkonce_odr>} {
    %0 = "polygeist.memref2pointer"(%arg0) : (memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>) -> !llvm.ptr
    %1 = "polygeist.memref2pointer"(%arg1) : (memref<?x!llvm.struct<(struct<(i8)>, i64, i64)>>) -> !llvm.ptr
    %2 = llvm.getelementptr %1[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
    %3 = llvm.load %2 : !llvm.ptr -> i64
    %4 = llvm.getelementptr %0[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
    llvm.store %3, %4 : i64, !llvm.ptr
    %5 = llvm.getelementptr %1[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
    %6 = llvm.load %5 : !llvm.ptr -> i64
    %7 = llvm.getelementptr %0[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(struct<(i8)>, i64, i64)>
    llvm.store %6, %7 : i64, !llvm.ptr
    return
  }
}
