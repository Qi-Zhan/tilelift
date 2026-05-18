module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_dwconv1d_forward_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: f32, %arg4: i32, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c768_i32 = arith.constant 768 : i32
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c3_i32 = arith.constant 3 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2_i32 = arith.constant 2 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = arith.muli %arg4, %arg5 : i32
    %1 = arith.divsi %0, %c8_i32 : i32
    %2 = arith.shrsi %arg6, %c2_i32 : i32
    %3 = arith.index_cast %1 : i32 to index
    %4 = arith.index_cast %2 : i32 to index
    %5 = arith.muli %arg6, %0 : i32
    %6 = arith.divsi %5, %c8_i32 : i32
    %7 = "polygeist.memref2pointer"(%arg0) : (memref<?xf32>) -> !llvm.ptr
    %8 = "polygeist.memref2pointer"(%arg1) : (memref<?xf32>) -> !llvm.ptr
    %9 = arith.index_cast %arg6 : i32 to index
    %10 = arith.muli %9, %c4 : index
    %11 = arith.index_cast %10 : index to i64
    %12 = "polygeist.memref2pointer"(%arg2) : (memref<?xf32>) -> !llvm.ptr
    scf.parallel (%arg7) = (%c0) to (%3) step (%c1) {
      %alloca = memref.alloca() : memref<768xf32>
      %alloca_0 = memref.alloca() : memref<6144xf32>
      "polygeist.noop"(%c0, %arg7, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %13 = "polygeist.memref2pointer"(%alloca_0) : (memref<6144xf32>) -> !llvm.ptr
      %14 = "polygeist.memref2pointer"(%alloca) : (memref<768xf32>) -> !llvm.ptr
      %15 = arith.index_cast %arg7 : index to i32
      %16 = arith.muli %arg6, %15 : i32
      %17 = arith.remsi %15, %arg5 : i32
      %18 = arith.muli %arg6, %17 : i32
      %19 = llvm.getelementptr %14[%11] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %20 = llvm.getelementptr %19[-3] : (!llvm.ptr) -> !llvm.ptr, f32
      %21 = llvm.getelementptr %20[2] : (!llvm.ptr) -> !llvm.ptr, f32
      %22 = llvm.getelementptr %20[1] : (!llvm.ptr) -> !llvm.ptr, f32
      scf.parallel (%arg8) = (%c0) to (%4) step (%c1) {
        "polygeist.noop"(%arg8, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %alloca_1 = memref.alloca() : memref<8x4xf32>
        %23 = arith.index_cast %arg8 : index to i32
        %24 = arith.shli %23, %c2_i32 : i32
        %25 = arith.addi %24, %16 : i32
        %26 = arith.shrsi %24, %c2_i32 : i32
        %27 = arith.addi %24, %18 : i32
        %28 = arith.shrsi %27, %c2_i32 : i32
        %29 = arith.muli %28, %c4_i32 : i32
        %30 = llvm.getelementptr %7[%29] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        %31 = llvm.load %30 : !llvm.ptr -> f32
        %32 = arith.muli %26, %c4_i32 : i32
        %33 = llvm.getelementptr %14[%32] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        llvm.store %31, %33 : f32, !llvm.ptr
        %34 = arith.addi %29, %c1_i32 : i32
        %35 = llvm.getelementptr %7[%34] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        %36 = llvm.load %35 : !llvm.ptr -> f32
        %37 = arith.addi %32, %c1_i32 : i32
        %38 = llvm.getelementptr %14[%37] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        llvm.store %36, %38 : f32, !llvm.ptr
        %39 = arith.addi %29, %c2_i32 : i32
        %40 = llvm.getelementptr %7[%39] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        %41 = llvm.load %40 : !llvm.ptr -> f32
        %42 = arith.addi %32, %c2_i32 : i32
        %43 = llvm.getelementptr %14[%42] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        llvm.store %41, %43 : f32, !llvm.ptr
        %44 = arith.addi %29, %c3_i32 : i32
        %45 = llvm.getelementptr %7[%44] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        %46 = llvm.load %45 : !llvm.ptr -> f32
        %47 = arith.addi %32, %c3_i32 : i32
        %48 = llvm.getelementptr %14[%47] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        llvm.store %46, %48 : f32, !llvm.ptr
        scf.for %arg9 = %c0 to %c8 step %c1 {
          %58 = arith.index_cast %arg9 : index to i32
          %59 = arith.muli %58, %c768_i32 : i32
          %60 = arith.addi %24, %59 : i32
          %61 = arith.shrsi %60, %c2_i32 : i32
          %62 = arith.muli %6, %58 : i32
          %63 = arith.addi %25, %62 : i32
          %64 = arith.shrsi %63, %c2_i32 : i32
          %65 = arith.muli %64, %c4_i32 : i32
          %66 = llvm.getelementptr %8[%65] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %67 = llvm.load %66 : !llvm.ptr -> f32
          %68 = arith.muli %61, %c4_i32 : i32
          %69 = llvm.getelementptr %13[%68] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %67, %69 : f32, !llvm.ptr
          %70 = arith.addi %65, %c1_i32 : i32
          %71 = llvm.getelementptr %8[%70] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %72 = llvm.load %71 : !llvm.ptr -> f32
          %73 = arith.addi %68, %c1_i32 : i32
          %74 = llvm.getelementptr %13[%73] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %72, %74 : f32, !llvm.ptr
          %75 = arith.addi %65, %c2_i32 : i32
          %76 = llvm.getelementptr %8[%75] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %77 = llvm.load %76 : !llvm.ptr -> f32
          %78 = arith.addi %68, %c2_i32 : i32
          %79 = llvm.getelementptr %13[%78] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %77, %79 : f32, !llvm.ptr
          %80 = arith.addi %65, %c3_i32 : i32
          %81 = llvm.getelementptr %8[%80] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %82 = llvm.load %81 : !llvm.ptr -> f32
          %83 = arith.addi %68, %c3_i32 : i32
          %84 = llvm.getelementptr %13[%83] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %82, %84 : f32, !llvm.ptr
        }
        "polygeist.barrier"(%arg8, %c0, %c0) : (index, index, index) -> ()
        scf.for %arg9 = %c0 to %c8 step %c1 {
          memref.store %arg3, %alloca_1[%arg9, %c0] : memref<8x4xf32>
          memref.store %arg3, %alloca_1[%arg9, %c1] : memref<8x4xf32>
          memref.store %arg3, %alloca_1[%arg9, %c2] : memref<8x4xf32>
          memref.store %arg3, %alloca_1[%arg9, %c3] : memref<8x4xf32>
        }
        %49 = arith.addi %24, %c1_i32 : i32
        %50 = arith.index_cast %49 : i32 to index
        %51 = arith.subi %c0_i32, %24 : i32
        %52 = llvm.getelementptr %19[%51] : (!llvm.ptr, i32) -> !llvm.ptr, f32
        scf.for %arg9 = %c0 to %50 step %c1 {
          %58 = arith.index_cast %arg9 : index to i32
          %59 = llvm.getelementptr %52[%58] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          %60 = llvm.getelementptr %59[-4] : (!llvm.ptr) -> !llvm.ptr, f32
          %61 = llvm.getelementptr %60[3] : (!llvm.ptr) -> !llvm.ptr, f32
          %62 = llvm.getelementptr %60[2] : (!llvm.ptr) -> !llvm.ptr, f32
          %63 = llvm.getelementptr %60[1] : (!llvm.ptr) -> !llvm.ptr, f32
          %64 = llvm.load %61 : !llvm.ptr -> f32
          %65 = llvm.load %62 : !llvm.ptr -> f32
          %66 = llvm.load %63 : !llvm.ptr -> f32
          %67 = llvm.load %60 : !llvm.ptr -> f32
          scf.for %arg10 = %c0 to %c8 step %c1 {
            %68 = arith.index_cast %arg10 : index to i32
            %69 = arith.muli %68, %c768_i32 : i32
            %70 = arith.addi %58, %69 : i32
            %71 = arith.index_cast %70 : i32 to index
            %72 = memref.load %alloca_0[%71] : memref<6144xf32>
            %73 = arith.mulf %64, %72 : f32
            %74 = memref.load %alloca_1[%arg10, %c0] : memref<8x4xf32>
            %75 = arith.addf %74, %73 : f32
            memref.store %75, %alloca_1[%arg10, %c0] : memref<8x4xf32>
            %76 = arith.mulf %65, %72 : f32
            %77 = memref.load %alloca_1[%arg10, %c1] : memref<8x4xf32>
            %78 = arith.addf %77, %76 : f32
            memref.store %78, %alloca_1[%arg10, %c1] : memref<8x4xf32>
            %79 = arith.mulf %66, %72 : f32
            %80 = memref.load %alloca_1[%arg10, %c2] : memref<8x4xf32>
            %81 = arith.addf %80, %79 : f32
            memref.store %81, %alloca_1[%arg10, %c2] : memref<8x4xf32>
            %82 = arith.mulf %67, %72 : f32
            %83 = memref.load %alloca_1[%arg10, %c3] : memref<8x4xf32>
            %84 = arith.addf %83, %82 : f32
            memref.store %84, %alloca_1[%arg10, %c3] : memref<8x4xf32>
          }
        }
        %53 = arith.index_cast %24 : i32 to index
        %54 = arith.addi %53, %c1 : index
        %55 = llvm.load %21 : !llvm.ptr -> f32
        %56 = llvm.load %22 : !llvm.ptr -> f32
        %57 = llvm.load %20 : !llvm.ptr -> f32
        scf.for %arg9 = %c0 to %c8 step %c1 {
          %58 = arith.index_cast %arg9 : index to i32
          %59 = arith.muli %58, %c768_i32 : i32
          %60 = arith.index_cast %59 : i32 to index
          %61 = arith.addi %54, %60 : index
          %62 = memref.load %alloca_0[%61] : memref<6144xf32>
          %63 = arith.mulf %55, %62 : f32
          %64 = memref.load %alloca_1[%arg9, %c1] : memref<8x4xf32>
          %65 = arith.addf %64, %63 : f32
          memref.store %65, %alloca_1[%arg9, %c1] : memref<8x4xf32>
          %66 = memref.load %alloca_0[%61] : memref<6144xf32>
          %67 = arith.mulf %56, %66 : f32
          %68 = memref.load %alloca_1[%arg9, %c2] : memref<8x4xf32>
          %69 = arith.addf %68, %67 : f32
          memref.store %69, %alloca_1[%arg9, %c2] : memref<8x4xf32>
          %70 = arith.addi %61, %c1 : index
          %71 = memref.load %alloca_0[%70] : memref<6144xf32>
          %72 = arith.mulf %55, %71 : f32
          %73 = arith.addf %69, %72 : f32
          memref.store %73, %alloca_1[%arg9, %c2] : memref<8x4xf32>
          %74 = memref.load %alloca_0[%61] : memref<6144xf32>
          %75 = arith.mulf %57, %74 : f32
          %76 = memref.load %alloca_1[%arg9, %c3] : memref<8x4xf32>
          %77 = arith.addf %76, %75 : f32
          memref.store %77, %alloca_1[%arg9, %c3] : memref<8x4xf32>
          %78 = memref.load %alloca_0[%70] : memref<6144xf32>
          %79 = arith.mulf %56, %78 : f32
          %80 = arith.addf %77, %79 : f32
          memref.store %80, %alloca_1[%arg9, %c3] : memref<8x4xf32>
          %81 = arith.addi %61, %c2 : index
          %82 = memref.load %alloca_0[%81] : memref<6144xf32>
          %83 = arith.mulf %55, %82 : f32
          %84 = arith.addf %80, %83 : f32
          memref.store %84, %alloca_1[%arg9, %c3] : memref<8x4xf32>
          %85 = arith.muli %6, %58 : i32
          %86 = arith.addi %25, %85 : i32
          %87 = arith.shrsi %86, %c2_i32 : i32
          %88 = memref.load %alloca_1[%arg9, %c0] : memref<8x4xf32>
          %89 = arith.muli %87, %c4_i32 : i32
          %90 = llvm.getelementptr %12[%89] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %88, %90 : f32, !llvm.ptr
          %91 = arith.addi %89, %c1_i32 : i32
          %92 = llvm.getelementptr %12[%91] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %65, %92 : f32, !llvm.ptr
          %93 = arith.addi %89, %c2_i32 : i32
          %94 = llvm.getelementptr %12[%93] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %73, %94 : f32, !llvm.ptr
          %95 = arith.addi %89, %c3_i32 : i32
          %96 = llvm.getelementptr %12[%95] : (!llvm.ptr, i32) -> !llvm.ptr, f32
          llvm.store %84, %96 : f32, !llvm.ptr
        }
        scf.yield
      }
      scf.yield
    }
    return
  }
}
