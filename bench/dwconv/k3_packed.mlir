#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
#set1 = affine_set<(d0, d1)[s0, s1] : (((d0 + d1 * 256) floordiv s0) mod s1 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_dwconv_k3_packed_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0 = arith.constant 0 : index
    %c-1_i32 = arith.constant -1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.index_cast %arg5 : i32 to index
    %1 = arith.index_cast %arg6 : i32 to index
    %2 = arith.index_cast %arg7 : i32 to index
    %3 = arith.muli %arg4, %arg5 : i32
    %4 = arith.muli %3, %arg6 : i32
    %5 = arith.muli %4, %arg7 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.addi %5, %c255_i32 : i32
    %8 = arith.divsi %7, %c256_i32 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = arith.addi %arg6, %c-1_i32 : i32
    %11 = arith.addi %arg7, %c-1_i32 : i32
    affine.parallel (%arg8) = (0) to (symbol(%9)) {
      "polygeist.noop"(%arg8, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %12 = arith.index_cast %arg8 : index to i32
      %13 = arith.muli %12, %c256_i32 : i32
      affine.parallel (%arg9) = (0) to (256) {
        "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %14 = arith.index_cast %arg9 : index to i32
        %15 = arith.addi %13, %14 : i32
        %16 = arith.divsi %15, %arg7 : i32
        %17 = arith.divsi %16, %arg6 : i32
        %18 = arith.muli %17, %arg6 : i32
        %19 = arith.subi %16, %18 : i32
        %20 = arith.addi %19, %c-1_i32 : i32
        %21 = arith.cmpi slt, %20, %c0_i32 : i32
        %22 = arith.select %21, %c0_i32, %20 : i32
        %23 = arith.muli %22, %arg7 : i32
        %24 = arith.index_cast %23 : i32 to index
        %25 = arith.muli %19, %arg7 : i32
        %26 = arith.index_cast %25 : i32 to index
        %27 = arith.addi %19, %c1_i32 : i32
        %28 = arith.cmpi slt, %27, %arg6 : i32
        %29 = arith.select %28, %27, %10 : i32
        %30 = arith.muli %29, %arg7 : i32
        %31 = arith.index_cast %30 : i32 to index
        %32 = arith.muli %18, %arg7 : i32
        %33 = arith.index_cast %32 : i32 to index
        %34 = arith.muli %16, %arg7 : i32
        %35 = arith.subi %15, %34 : i32
        %36 = arith.index_cast %35 : i32 to index
        %37 = arith.addi %35, %c-1_i32 : i32
        %38 = arith.cmpi slt, %37, %c0_i32 : i32
        %39 = arith.select %38, %c0_i32, %37 : i32
        %40 = arith.index_cast %39 : i32 to index
        %41 = arith.addi %35, %c1_i32 : i32
        %42 = arith.cmpi slt, %41, %arg7 : i32
        %43 = arith.select %42, %41, %11 : i32
        %44 = arith.index_cast %43 : i32 to index
        affine.if #set(%arg9, %arg8)[%6] {
          %45 = affine.load %arg2[(((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)] : memref<?xf32>
          %46 = arith.cmpi sge, %20, %c0_i32 : i32
          %47 = affine.if #set1(%arg9, %arg8)[%2, %1] -> f32 {
            %111 = arith.cmpi sge, %37, %c0_i32 : i32
            %112 = arith.select %111, %cst_0, %cst : f32
            affine.yield %112 : f32
          } else {
            affine.yield %cst : f32
          }
          %48 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9] : memref<?xf32>
          %49 = arith.mulf %47, %48 : f32
          %50 = arith.addi %33, %24 : index
          %51 = arith.addi %50, %40 : index
          %52 = memref.load %arg0[%51] : memref<?xf32>
          %53 = arith.mulf %49, %52 : f32
          %54 = arith.addf %45, %53 : f32
          %55 = arith.select %46, %cst_0, %cst : f32
          %56 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9 + 1] : memref<?xf32>
          %57 = arith.mulf %55, %56 : f32
          %58 = arith.addi %50, %36 : index
          %59 = memref.load %arg0[%58] : memref<?xf32>
          %60 = arith.mulf %57, %59 : f32
          %61 = arith.addf %54, %60 : f32
          %62 = affine.if #set1(%arg9, %arg8)[%2, %1] -> f32 {
            %111 = arith.select %42, %cst_0, %cst : f32
            affine.yield %111 : f32
          } else {
            affine.yield %cst : f32
          }
          %63 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9 + 2] : memref<?xf32>
          %64 = arith.mulf %62, %63 : f32
          %65 = arith.addi %50, %44 : index
          %66 = memref.load %arg0[%65] : memref<?xf32>
          %67 = arith.mulf %64, %66 : f32
          %68 = arith.addf %61, %67 : f32
          %69 = arith.cmpi sge, %37, %c0_i32 : i32
          %70 = arith.select %69, %cst_0, %cst : f32
          %71 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9 + 3] : memref<?xf32>
          %72 = arith.mulf %70, %71 : f32
          %73 = arith.addi %33, %26 : index
          %74 = arith.addi %73, %40 : index
          %75 = memref.load %arg0[%74] : memref<?xf32>
          %76 = arith.mulf %72, %75 : f32
          %77 = arith.addf %68, %76 : f32
          %78 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9 + 4] : memref<?xf32>
          %79 = affine.load %arg0[(%arg9 + %arg8 * 256) mod symbol(%2) + (((%arg9 + %arg8 * 256) floordiv symbol(%2)) mod symbol(%1)) * symbol(%2) + ((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) * symbol(%1)) * symbol(%2)] : memref<?xf32>
          %80 = arith.mulf %78, %79 : f32
          %81 = arith.addf %77, %80 : f32
          %82 = arith.select %42, %cst_0, %cst : f32
          %83 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9 + 5] : memref<?xf32>
          %84 = arith.mulf %82, %83 : f32
          %85 = arith.addi %73, %44 : index
          %86 = memref.load %arg0[%85] : memref<?xf32>
          %87 = arith.mulf %84, %86 : f32
          %88 = arith.addf %81, %87 : f32
          %89 = arith.select %28, %70, %cst : f32
          %90 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9 + 6] : memref<?xf32>
          %91 = arith.mulf %89, %90 : f32
          %92 = arith.addi %33, %31 : index
          %93 = arith.addi %92, %40 : index
          %94 = memref.load %arg0[%93] : memref<?xf32>
          %95 = arith.mulf %91, %94 : f32
          %96 = arith.addf %88, %95 : f32
          %97 = arith.select %28, %cst_0, %cst : f32
          %98 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9 + 7] : memref<?xf32>
          %99 = arith.mulf %97, %98 : f32
          %100 = arith.addi %92, %36 : index
          %101 = memref.load %arg0[%100] : memref<?xf32>
          %102 = arith.mulf %99, %101 : f32
          %103 = arith.addf %96, %102 : f32
          %104 = arith.select %28, %82, %cst : f32
          %105 = affine.load %arg1[((((%arg9 + %arg8 * 256) floordiv symbol(%2)) floordiv symbol(%1)) mod symbol(%0)) * 9 + 8] : memref<?xf32>
          %106 = arith.mulf %104, %105 : f32
          %107 = arith.addi %92, %44 : index
          %108 = memref.load %arg0[%107] : memref<?xf32>
          %109 = arith.mulf %106, %108 : f32
          %110 = arith.addf %103, %109 : f32
          affine.store %110, %arg3[%arg9 + %arg8 * 256] : memref<?xf32>
        }
      }
    }
    return
  }
}
