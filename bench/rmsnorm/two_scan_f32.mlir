#map = affine_map<(d0)[s0] -> ((d0 * -4 + s0 + 1023) floordiv 1024)>
#set = affine_set<(d0) : (d0 mod 32 == 0)>
#set1 = affine_set<(d0) : (d0 floordiv 32 == 0)>
#set2 = affine_set<(d0) : (-d0 + (d0 floordiv 32) * 32 + 7 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_rmsnorm_two_scan_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i64, %arg4: i64, %arg5: f32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1024 = arith.constant 1024 : index
    %c0_i32 = arith.constant 0 : i32
    %c31_i32 = arith.constant 31 : i32
    %c32 = arith.constant 32 : index
    %c1_i32 = arith.constant 1 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c16_i32 = arith.constant 16 : i32
    %c32_i32 = arith.constant 32 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c128_i32 = arith.constant 128 : i32
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %0 = arith.trunci %arg4 : i64 to i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.index_cast %arg3 : i64 to index
    %3 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %4 = arith.sitofp %arg3 : i64 to f32
    %5 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %6 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    affine.parallel (%arg6) = (0) to (symbol(%1)) {
      %alloca = memref.alloca() : memref<32xf32>
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %7 = arith.index_cast %arg6 : index to i32
      %8 = arith.extsi %7 : i32 to i64
      %9 = arith.muli %8, %arg3 : i64
      %10 = arith.index_cast %9 : i64 to index
      affine.parallel (%arg7) = (0) to (256) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_0 = memref.alloca() : memref<f32>
        %alloca_1 = memref.alloca() : memref<f32>
        %alloca_2 = memref.alloca() : memref<4xf32>
        %alloca_3 = memref.alloca() : memref<4xf32>
        %alloca_4 = memref.alloca() : memref<f32>
        %alloca_5 = memref.alloca() : memref<4xf32>
        %11 = arith.index_cast %arg7 : index to i32
        %12 = arith.divui %11, %c32_i32 : i32
        %13 = arith.remui %11, %c32_i32 : i32
        %14 = arith.muli %12, %c128_i32 : i32
        %15 = arith.muli %13, %c4_i32 : i32
        %16 = arith.addi %14, %15 : i32
        affine.store %cst, %alloca_4[] : memref<f32>
        %17 = arith.index_cast %16 : i32 to index
        %18 = "polygeist.memref2pointer"(%alloca_5) : (memref<4xf32>) -> !llvm.ptr
        %19 = llvm.getelementptr %18[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %20 = llvm.getelementptr %18[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %21 = llvm.getelementptr %18[3] : (!llvm.ptr) -> !llvm.ptr, i32
        affine.for %arg8 = 0 to #map(%arg7)[%2] {
          %41 = arith.muli %arg8, %c1024 : index
          %42 = arith.addi %17, %41 : index
          %43 = arith.addi %42, %10 : index
          %44 = arith.muli %43, %c4 : index
          %45 = arith.index_cast %44 : index to i64
          %46 = llvm.getelementptr %3[%45] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %47 = llvm.load %46 : !llvm.ptr -> i32
          llvm.store %47, %18 : i32, !llvm.ptr
          %48 = llvm.getelementptr %46[1] : (!llvm.ptr) -> !llvm.ptr, i32
          %49 = llvm.load %48 : !llvm.ptr -> i32
          llvm.store %49, %19 : i32, !llvm.ptr
          %50 = llvm.getelementptr %46[2] : (!llvm.ptr) -> !llvm.ptr, i32
          %51 = llvm.load %50 : !llvm.ptr -> i32
          llvm.store %51, %20 : i32, !llvm.ptr
          %52 = llvm.getelementptr %46[3] : (!llvm.ptr) -> !llvm.ptr, i32
          %53 = llvm.load %52 : !llvm.ptr -> i32
          llvm.store %53, %21 : i32, !llvm.ptr
          affine.for %arg9 = 0 to 4 {
            %54 = affine.load %alloca_5[%arg9] : memref<4xf32>
            %55 = arith.mulf %54, %54 : f32
            %56 = affine.load %alloca_4[] : memref<f32>
            %57 = arith.addf %56, %55 : f32
            affine.store %57, %alloca_4[] : memref<f32>
          }
        }
        %22 = arith.remsi %arg7, %c32 : index
        %23 = arith.addi %22, %c32 : index
        %24 = arith.cmpi slt, %22, %c0 : index
        %25 = arith.select %24, %23, %22 : index
        %26 = affine.load %alloca_4[] : memref<f32>
        %27 = arith.addf %26, %cst : f32
        affine.store %27, %alloca_0[] : memref<f32>
        %28:2 = scf.while (%arg8 = %c16_i32, %arg9 = %27) : (i32, f32) -> (f32, i32) {
          %41 = arith.cmpi sgt, %arg8, %c0_i32 : i32
          scf.condition(%41) %arg9, %arg8 : f32, i32
        } do {
        ^bb0(%arg8: f32, %arg9: i32):
          %41 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg8, %arg9, %c31_i32) : (i32, f32, i32, i32) -> f32
          %42 = affine.load %alloca_0[] : memref<f32>
          %43 = arith.addf %41, %42 : f32
          affine.store %43, %alloca_0[] : memref<f32>
          %44 = arith.shrsi %arg9, %c1_i32 : i32
          scf.yield %44, %43 : i32, f32
        }
        affine.if #set(%arg7) {
          affine.store %28#0, %alloca[%arg7 floordiv 32] : memref<32xf32>
        }
        "polygeist.barrier"(%arg7, %c0, %c0) : (index, index, index) -> ()
        affine.if #set1(%arg7) {
          %41 = affine.if #set2(%arg7) -> f32 {
            %43 = memref.load %alloca[%25] : memref<32xf32>
            affine.yield %43 : f32
          } else {
            affine.yield %cst : f32
          }
          affine.store %41, %alloca_1[] : memref<f32>
          %42:2 = scf.while (%arg8 = %c16_i32, %arg9 = %41) : (i32, f32) -> (f32, i32) {
            %43 = arith.cmpi sgt, %arg8, %c0_i32 : i32
            scf.condition(%43) %arg9, %arg8 : f32, i32
          } do {
          ^bb0(%arg8: f32, %arg9: i32):
            %43 = func.call @__nvvm_shfl_sync_bfly_f32(%c-1_i32, %arg8, %arg9, %c31_i32) : (i32, f32, i32, i32) -> f32
            %44 = affine.load %alloca_1[] : memref<f32>
            %45 = arith.addf %43, %44 : f32
            affine.store %45, %alloca_1[] : memref<f32>
            %46 = arith.shrsi %arg9, %c1_i32 : i32
            scf.yield %46, %45 : i32, f32
          }
          affine.if #set(%arg7) {
            affine.store %42#0, %alloca[0] : memref<32xf32>
          }
        }
        "polygeist.barrier"(%arg7, %c0, %c0) : (index, index, index) -> ()
        %29 = affine.load %alloca[0] : memref<32xf32>
        %30 = arith.divf %29, %4 : f32
        %31 = arith.addf %30, %arg5 : f32
        %32 = func.call @__nv_rsqrtf(%31) : (f32) -> f32
        %33 = "polygeist.memref2pointer"(%alloca_3) : (memref<4xf32>) -> !llvm.ptr
        %34 = llvm.getelementptr %33[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %35 = llvm.getelementptr %33[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %36 = llvm.getelementptr %33[3] : (!llvm.ptr) -> !llvm.ptr, i32
        %37 = "polygeist.memref2pointer"(%alloca_2) : (memref<4xf32>) -> !llvm.ptr
        %38 = llvm.getelementptr %37[1] : (!llvm.ptr) -> !llvm.ptr, i32
        %39 = llvm.getelementptr %37[2] : (!llvm.ptr) -> !llvm.ptr, i32
        %40 = llvm.getelementptr %37[3] : (!llvm.ptr) -> !llvm.ptr, i32
        affine.for %arg8 = 0 to #map(%arg7)[%2] {
          %41 = arith.muli %arg8, %c1024 : index
          %42 = arith.addi %17, %41 : index
          %43 = arith.addi %42, %10 : index
          %44 = arith.muli %43, %c4 : index
          %45 = arith.index_cast %44 : index to i64
          %46 = llvm.getelementptr %3[%45] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %47 = llvm.load %46 : !llvm.ptr -> i32
          llvm.store %47, %18 : i32, !llvm.ptr
          %48 = llvm.getelementptr %46[1] : (!llvm.ptr) -> !llvm.ptr, i32
          %49 = llvm.load %48 : !llvm.ptr -> i32
          llvm.store %49, %19 : i32, !llvm.ptr
          %50 = llvm.getelementptr %46[2] : (!llvm.ptr) -> !llvm.ptr, i32
          %51 = llvm.load %50 : !llvm.ptr -> i32
          llvm.store %51, %20 : i32, !llvm.ptr
          %52 = llvm.getelementptr %46[3] : (!llvm.ptr) -> !llvm.ptr, i32
          %53 = llvm.load %52 : !llvm.ptr -> i32
          llvm.store %53, %21 : i32, !llvm.ptr
          %54 = arith.muli %42, %c4 : index
          %55 = arith.index_cast %54 : index to i64
          %56 = llvm.getelementptr %5[%55] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %57 = llvm.load %56 : !llvm.ptr -> i32
          llvm.store %57, %33 : i32, !llvm.ptr
          %58 = llvm.getelementptr %56[1] : (!llvm.ptr) -> !llvm.ptr, i32
          %59 = llvm.load %58 : !llvm.ptr -> i32
          llvm.store %59, %34 : i32, !llvm.ptr
          %60 = llvm.getelementptr %56[2] : (!llvm.ptr) -> !llvm.ptr, i32
          %61 = llvm.load %60 : !llvm.ptr -> i32
          llvm.store %61, %35 : i32, !llvm.ptr
          %62 = llvm.getelementptr %56[3] : (!llvm.ptr) -> !llvm.ptr, i32
          %63 = llvm.load %62 : !llvm.ptr -> i32
          llvm.store %63, %36 : i32, !llvm.ptr
          affine.for %arg9 = 0 to 4 {
            %72 = affine.load %alloca_5[%arg9] : memref<4xf32>
            %73 = arith.mulf %72, %32 : f32
            %74 = affine.load %alloca_3[%arg9] : memref<4xf32>
            %75 = arith.mulf %73, %74 : f32
            affine.store %75, %alloca_2[%arg9] : memref<4xf32>
          }
          %64 = llvm.getelementptr %6[%45] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %65 = llvm.load %37 : !llvm.ptr -> i32
          llvm.store %65, %64 : i32, !llvm.ptr
          %66 = llvm.load %38 : !llvm.ptr -> i32
          %67 = llvm.getelementptr %64[1] : (!llvm.ptr) -> !llvm.ptr, i32
          llvm.store %66, %67 : i32, !llvm.ptr
          %68 = llvm.load %39 : !llvm.ptr -> i32
          %69 = llvm.getelementptr %64[2] : (!llvm.ptr) -> !llvm.ptr, i32
          llvm.store %68, %69 : i32, !llvm.ptr
          %70 = llvm.load %40 : !llvm.ptr -> i32
          %71 = llvm.getelementptr %64[3] : (!llvm.ptr) -> !llvm.ptr, i32
          llvm.store %70, %71 : i32, !llvm.ptr
        }
      }
    }
    return
  }
  func.func private @__nv_rsqrtf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_shfl_sync_bfly_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
