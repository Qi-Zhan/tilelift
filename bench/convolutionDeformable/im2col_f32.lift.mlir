module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  llvm.mlir.global internal constant @str2("error in modulated_deformable_col2im_coord_cuda: %s\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @str1("error in modulated_deformable_col2im_cuda: %s\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @str0("error in modulated_deformable_im2col_cuda: %s\0A\00") {addr_space = 0 : i32}
  llvm.func @printf(!llvm.ptr, ...) -> i32
  func.func @modulated_deformable_im2col_cuda(%arg0: memref<?x!llvm.struct<()>>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 1.000000e+00 : f32
    %c-1_i32 = arith.constant -1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %cst_1 = arith.constant -1.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c512 = arith.constant 512 : index
    %c511_i32 = arith.constant 511 : i32
    %c0_i32 = arith.constant 0 : i32
    %c512_i32 = arith.constant 512 : i32
    %0 = arith.divsi %arg5, %arg18 : i32
    %1 = arith.muli %arg5, %arg4 : i32
    %2 = arith.muli %1, %arg8 : i32
    %3 = arith.muli %2, %arg9 : i32
    %4 = arith.addi %3, %c511_i32 : i32
    %5 = arith.divsi %4, %c512_i32 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = "polygeist.memref2pointer"(%arg0) : (memref<?x!llvm.struct<()>>) -> !llvm.ptr
    %8 = "polygeist.pointer2memref"(%7) : (!llvm.ptr) -> memref<?xi8>
    %9 = "polygeist.stream2token"(%8) : (memref<?xi8>) -> !async.token
    %token = async.execute [%9] {
      %12 = arith.index_cast %arg10 : i32 to index
      %13 = arith.muli %5, %c512_i32 : i32
      %14 = arith.index_cast %3 : i32 to index
      %15 = arith.index_cast %13 : i32 to index
      %16 = arith.index_cast %arg11 : i32 to index
      %17 = arith.sitofp %arg6 : i32 to f32
      %18 = arith.sitofp %arg7 : i32 to f32
      %19 = arith.muli %arg8, %arg9 : i32
      %20 = arith.index_cast %19 : i32 to index
      %21 = arith.addi %arg7, %c-1_i32 : i32
      %22 = arith.addi %arg6, %c-1_i32 : i32
      scf.parallel (%arg20) = (%c0) to (%6) step (%c1) {
        "polygeist.noop"(%arg20, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
        %23 = arith.index_cast %arg20 : index to i32
        %24 = arith.muli %23, %c512_i32 : i32
        scf.parallel (%arg21) = (%c0) to (%c512) step (%c1) {
          "polygeist.noop"(%arg21, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
          %25 = arith.index_cast %arg21 : index to i32
          %26 = arith.addi %24, %25 : i32
          %27 = arith.index_cast %26 : i32 to index
          scf.for %arg22 = %27 to %14 step %15 {
            %28 = arith.subi %arg22, %27 : index
            %29 = arith.divui %28, %15 : index
            %30 = arith.muli %29, %15 : index
            %31 = arith.addi %27, %30 : index
            %32 = arith.index_cast %31 : index to i32
            %33 = arith.remsi %32, %arg9 : i32
            %34 = arith.divsi %32, %arg9 : i32
            %35 = arith.remsi %34, %arg8 : i32
            %36 = arith.divsi %34, %arg8 : i32
            %37 = arith.divsi %36, %arg5 : i32
            %38 = arith.remsi %37, %arg4 : i32
            %39 = arith.remsi %36, %arg5 : i32
            %40 = arith.muli %39, %arg10 : i32
            %41 = arith.muli %40, %arg11 : i32
            %42 = arith.divsi %39, %0 : i32
            %43 = arith.muli %35, %arg14 : i32
            %44 = arith.subi %43, %arg12 : i32
            %45 = arith.muli %33, %arg15 : i32
            %46 = arith.subi %45, %arg13 : i32
            %47 = arith.muli %38, %arg5 : i32
            %48 = arith.muli %47, %arg11 : i32
            %49 = arith.muli %48, %arg10 : i32
            %50 = arith.addi %49, %41 : i32
            %51 = arith.muli %50, %arg8 : i32
            %52 = arith.addi %51, %35 : i32
            %53 = arith.muli %52, %arg9 : i32
            %54 = arith.index_cast %53 : i32 to index
            %55 = arith.index_cast %33 : i32 to index
            %56 = arith.addi %55, %54 : index
            %57 = "polygeist.subindex"(%arg19, %56) : (memref<?xf32>, index) -> memref<?xf32>
            %58 = arith.addi %47, %39 : i32
            %59 = arith.muli %58, %arg6 : i32
            %60 = arith.muli %59, %arg7 : i32
            %61 = arith.index_cast %60 : i32 to index
            %62 = arith.muli %38, %arg18 : i32
            %63 = arith.addi %62, %42 : i32
            %64 = arith.muli %63, %c2_i32 : i32
            %65 = arith.muli %64, %arg10 : i32
            %66 = arith.muli %65, %arg11 : i32
            %67 = arith.muli %66, %arg8 : i32
            %68 = arith.muli %67, %arg9 : i32
            %69 = arith.index_cast %68 : i32 to index
            %70 = arith.muli %63, %arg10 : i32
            %71 = arith.muli %70, %arg11 : i32
            %72 = arith.muli %71, %arg8 : i32
            %73 = arith.muli %72, %arg9 : i32
            %74 = arith.index_cast %73 : i32 to index
            %75 = scf.for %arg23 = %c0 to %12 step %c1 iter_args(%arg24 = %57) -> (memref<?xf32>) {
              %76 = arith.index_cast %arg23 : index to i32
              %77 = arith.muli %76, %arg11 : i32
              %78 = arith.muli %76, %arg16 : i32
              %79 = arith.addi %44, %78 : i32
              %80 = arith.sitofp %79 : i32 to f32
              %81 = scf.for %arg25 = %c0 to %16 step %c1 iter_args(%arg26 = %arg24) -> (memref<?xf32>) {
                %82 = arith.index_cast %arg25 : index to i32
                %83 = arith.addi %77, %82 : i32
                %84 = arith.muli %83, %c2_i32 : i32
                %85 = arith.muli %84, %arg8 : i32
                %86 = arith.addi %85, %35 : i32
                %87 = arith.muli %86, %arg9 : i32
                %88 = arith.addi %87, %33 : i32
                %89 = arith.addi %84, %c1_i32 : i32
                %90 = arith.muli %89, %arg8 : i32
                %91 = arith.addi %90, %35 : i32
                %92 = arith.muli %91, %arg9 : i32
                %93 = arith.addi %92, %33 : i32
                %94 = arith.muli %83, %arg8 : i32
                %95 = arith.addi %94, %35 : i32
                %96 = arith.muli %95, %arg9 : i32
                %97 = arith.addi %96, %33 : i32
                %98 = arith.index_cast %88 : i32 to index
                %99 = arith.addi %98, %69 : index
                %100 = memref.load %arg2[%99] : memref<?xf32>
                %101 = arith.index_cast %93 : i32 to index
                %102 = arith.addi %101, %69 : index
                %103 = memref.load %arg2[%102] : memref<?xf32>
                %104 = arith.index_cast %97 : i32 to index
                %105 = arith.addi %104, %74 : index
                %106 = memref.load %arg3[%105] : memref<?xf32>
                %107 = arith.addf %80, %100 : f32
                %108 = arith.muli %82, %arg17 : i32
                %109 = arith.addi %46, %108 : i32
                %110 = arith.sitofp %109 : i32 to f32
                %111 = arith.addf %110, %103 : f32
                %112 = arith.cmpf ogt, %107, %cst_1 : f32
                %113 = arith.cmpf ogt, %111, %cst_1 : f32
                %114 = arith.cmpf olt, %107, %17 : f32
                %115 = arith.cmpf olt, %111, %18 : f32
                %116 = arith.andi %114, %115 : i1
                %117 = arith.andi %113, %116 : i1
                %118 = arith.andi %112, %117 : i1
                %119 = scf.if %118 -> (f32) {
                  %122 = func.call @__nv_floorf(%107) : (f32) -> f32
                  %123 = arith.fptosi %122 : f32 to i32
                  %124 = arith.muli %123, %arg7 : i32
                  %125 = arith.index_cast %124 : i32 to index
                  %126 = func.call @__nv_floorf(%111) : (f32) -> f32
                  %127 = arith.fptosi %126 : f32 to i32
                  %128 = arith.index_cast %127 : i32 to index
                  %129 = arith.addi %123, %c1_i32 : i32
                  %130 = arith.muli %129, %arg7 : i32
                  %131 = arith.index_cast %130 : i32 to index
                  %132 = arith.addi %127, %c1_i32 : i32
                  %133 = arith.sitofp %123 : i32 to f32
                  %134 = arith.subf %107, %133 : f32
                  %135 = arith.sitofp %127 : i32 to f32
                  %136 = arith.subf %111, %135 : f32
                  %137 = arith.subf %cst, %134 : f32
                  %138 = arith.subf %cst, %136 : f32
                  %139 = arith.cmpi sge, %123, %c0_i32 : i32
                  %140 = arith.cmpi sge, %127, %c0_i32 : i32
                  %141 = arith.andi %139, %140 : i1
                  %142 = scf.if %141 -> (f32) {
                    %162 = arith.addi %125, %128 : index
                    %163 = arith.addi %162, %61 : index
                    %164 = memref.load %arg1[%163] : memref<?xf32>
                    scf.yield %164 : f32
                  } else {
                    scf.yield %cst_0 : f32
                  }
                  %143 = arith.cmpi sle, %132, %21 : i32
                  %144 = arith.andi %139, %143 : i1
                  %145 = scf.if %144 -> (f32) {
                    %162 = arith.addi %125, %128 : index
                    %163 = arith.addi %162, %c1 : index
                    %164 = arith.addi %163, %61 : index
                    %165 = memref.load %arg1[%164] : memref<?xf32>
                    scf.yield %165 : f32
                  } else {
                    scf.yield %cst_0 : f32
                  }
                  %146 = arith.cmpi sle, %129, %22 : i32
                  %147 = arith.andi %146, %140 : i1
                  %148 = scf.if %147 -> (f32) {
                    %162 = arith.addi %131, %128 : index
                    %163 = arith.addi %162, %61 : index
                    %164 = memref.load %arg1[%163] : memref<?xf32>
                    scf.yield %164 : f32
                  } else {
                    scf.yield %cst_0 : f32
                  }
                  %149 = arith.andi %146, %143 : i1
                  %150 = scf.if %149 -> (f32) {
                    %162 = arith.addi %131, %128 : index
                    %163 = arith.addi %162, %c1 : index
                    %164 = arith.addi %163, %61 : index
                    %165 = memref.load %arg1[%164] : memref<?xf32>
                    scf.yield %165 : f32
                  } else {
                    scf.yield %cst_0 : f32
                  }
                  %151 = arith.mulf %137, %138 : f32
                  %152 = arith.mulf %137, %136 : f32
                  %153 = arith.mulf %134, %138 : f32
                  %154 = arith.mulf %134, %136 : f32
                  %155 = arith.mulf %151, %142 : f32
                  %156 = arith.mulf %152, %145 : f32
                  %157 = arith.addf %155, %156 : f32
                  %158 = arith.mulf %153, %148 : f32
                  %159 = arith.addf %157, %158 : f32
                  %160 = arith.mulf %154, %150 : f32
                  %161 = arith.addf %159, %160 : f32
                  scf.yield %161 : f32
                } else {
                  scf.yield %cst_0 : f32
                }
                %120 = arith.mulf %119, %106 : f32
                memref.store %120, %arg26[%c0] : memref<?xf32>
                %121 = "polygeist.subindex"(%arg26, %20) : (memref<?xf32>, index) -> memref<?xf32>
                scf.yield %121 : memref<?xf32>
              }
              scf.yield %81 : memref<?xf32>
            }
          }
          scf.yield
        }
        scf.yield
      }
      async.yield
    }
    %10 = call @cudaGetLastError() : () -> i32
    %11 = arith.cmpi ne, %10, %c0_i32 : i32
    scf.if %11 {
      %12 = llvm.mlir.addressof @str0 : !llvm.ptr
      %13 = llvm.getelementptr %12[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<47 x i8>
      %14 = func.call @cudaGetErrorString(%10) : (i32) -> memref<?xi8>
      %15 = "polygeist.memref2pointer"(%14) : (memref<?xi8>) -> !llvm.ptr
      %16 = llvm.call @printf(%13, %15) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
    }
    return
  }
  func.func @_Z10GET_BLOCKSi(%arg0: i32) -> i32 attributes {llvm.linkage = #llvm.linkage<linkonce_odr>} {
    %c511_i32 = arith.constant 511 : i32
    %c512_i32 = arith.constant 512 : i32
    %0 = arith.addi %arg0, %c511_i32 : i32
    %1 = arith.divsi %0, %c512_i32 : i32
    return %1 : i32
  }
  func.func private @cudaGetLastError() -> i32 attributes {llvm.linkage = #llvm.linkage<external>}
  func.func private @cudaGetErrorString(i32) -> memref<?xi8> attributes {llvm.linkage = #llvm.linkage<external>}
  func.func @modulated_deformable_col2im_cuda(%arg0: memref<?x!llvm.struct<()>>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 1.000000e+00 : f32
    %c-2 = arith.constant -2 : index
    %c3 = arith.constant 3 : index
    %true = arith.constant true
    %cst_0 = arith.constant 0.000000e+00 : f32
    %cst_1 = arith.constant -1.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c512 = arith.constant 512 : index
    %c511_i32 = arith.constant 511 : i32
    %c0_i32 = arith.constant 0 : i32
    %c512_i32 = arith.constant 512 : i32
    %0 = arith.divsi %arg5, %arg18 : i32
    %1 = arith.muli %arg5, %arg10 : i32
    %2 = arith.muli %1, %arg11 : i32
    %3 = arith.muli %2, %arg4 : i32
    %4 = arith.muli %3, %arg8 : i32
    %5 = arith.muli %4, %arg9 : i32
    %6 = arith.addi %5, %c511_i32 : i32
    %7 = arith.divsi %6, %c512_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = "polygeist.memref2pointer"(%arg0) : (memref<?x!llvm.struct<()>>) -> !llvm.ptr
    %10 = "polygeist.pointer2memref"(%9) : (!llvm.ptr) -> memref<?xi8>
    %11 = "polygeist.stream2token"(%10) : (memref<?xi8>) -> !async.token
    %token = async.execute [%11] {
      %14 = arith.muli %7, %c512_i32 : i32
      %15 = arith.index_cast %5 : i32 to index
      %16 = arith.index_cast %14 : i32 to index
      %17 = arith.sitofp %arg6 : i32 to f32
      %18 = arith.sitofp %arg7 : i32 to f32
      scf.parallel (%arg20) = (%c0) to (%8) step (%c1) {
        "polygeist.noop"(%arg20, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
        %19 = arith.index_cast %arg20 : index to i32
        %20 = arith.muli %19, %c512_i32 : i32
        scf.parallel (%arg21) = (%c0) to (%c512) step (%c1) {
          "polygeist.noop"(%arg21, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
          %21 = arith.index_cast %arg21 : index to i32
          %22 = arith.addi %20, %21 : i32
          %23 = arith.index_cast %22 : i32 to index
          scf.for %arg22 = %23 to %15 step %16 {
            %24 = arith.subi %arg22, %23 : index
            %25 = arith.divui %24, %16 : index
            %26 = arith.muli %25, %16 : index
            %27 = arith.addi %23, %26 : index
            %28 = arith.index_cast %27 : index to i32
            %29 = arith.divsi %28, %arg9 : i32
            %30 = arith.divsi %29, %arg8 : i32
            %31 = arith.divsi %30, %arg4 : i32
            %32 = arith.remsi %31, %arg11 : i32
            %33 = arith.divsi %31, %arg11 : i32
            %34 = arith.remsi %33, %arg10 : i32
            %35 = arith.divsi %33, %arg10 : i32
            %36 = arith.divsi %35, %0 : i32
            %37 = arith.remsi %28, %arg9 : i32
            %38 = arith.remsi %29, %arg8 : i32
            %39 = arith.remsi %30, %arg4 : i32
            %40 = arith.muli %37, %arg15 : i32
            %41 = arith.subi %40, %arg12 : i32
            %42 = arith.muli %38, %arg14 : i32
            %43 = arith.subi %42, %arg12 : i32
            %44 = arith.muli %39, %arg18 : i32
            %45 = arith.addi %44, %36 : i32
            %46 = arith.muli %45, %c2_i32 : i32
            %47 = arith.muli %46, %arg10 : i32
            %48 = arith.muli %47, %arg11 : i32
            %49 = arith.muli %48, %arg8 : i32
            %50 = arith.muli %49, %arg9 : i32
            %51 = arith.index_cast %50 : i32 to index
            %52 = arith.muli %45, %arg10 : i32
            %53 = arith.muli %52, %arg11 : i32
            %54 = arith.muli %53, %arg8 : i32
            %55 = arith.muli %54, %arg9 : i32
            %56 = arith.index_cast %55 : i32 to index
            %57 = arith.muli %34, %arg11 : i32
            %58 = arith.addi %57, %32 : i32
            %59 = arith.muli %58, %c2_i32 : i32
            %60 = arith.muli %59, %arg8 : i32
            %61 = arith.addi %60, %38 : i32
            %62 = arith.muli %61, %arg9 : i32
            %63 = arith.addi %62, %37 : i32
            %64 = arith.addi %59, %c1_i32 : i32
            %65 = arith.muli %64, %arg8 : i32
            %66 = arith.addi %65, %38 : i32
            %67 = arith.muli %66, %arg9 : i32
            %68 = arith.addi %67, %37 : i32
            %69 = arith.muli %58, %arg8 : i32
            %70 = arith.addi %69, %38 : i32
            %71 = arith.muli %70, %arg9 : i32
            %72 = arith.addi %71, %37 : i32
            %73 = arith.index_cast %63 : i32 to index
            %74 = arith.addi %73, %51 : index
            %75 = memref.load %arg2[%74] : memref<?xf32>
            %76 = arith.index_cast %68 : i32 to index
            %77 = arith.addi %76, %51 : index
            %78 = memref.load %arg2[%77] : memref<?xf32>
            %79 = arith.index_cast %72 : i32 to index
            %80 = arith.addi %79, %56 : index
            %81 = memref.load %arg3[%80] : memref<?xf32>
            %82 = arith.muli %34, %arg16 : i32
            %83 = arith.addi %43, %82 : i32
            %84 = arith.sitofp %83 : i32 to f32
            %85 = arith.addf %84, %75 : f32
            %86 = arith.muli %32, %arg17 : i32
            %87 = arith.addi %41, %86 : i32
            %88 = arith.sitofp %87 : i32 to f32
            %89 = arith.addf %88, %78 : f32
            %90 = memref.load %arg1[%27] : memref<?xf32>
            %91 = arith.mulf %90, %81 : f32
            %92 = arith.fptosi %85 : f32 to i32
            %93 = arith.fptosi %89 : f32 to i32
            %94 = arith.muli %39, %arg5 : i32
            %95 = arith.addi %94, %35 : i32
            %96 = arith.muli %95, %arg6 : i32
            %97 = arith.addi %96, %92 : i32
            %98 = arith.cmpf ole, %85, %cst_1 : f32
            %99 = arith.addf %89, %cst : f32
            %100 = arith.addf %85, %cst : f32
            %101 = scf.if %98 -> (i1) {
              scf.yield %true : i1
            } else {
              %104 = arith.cmpf oge, %85, %17 : f32
              scf.yield %104 : i1
            }
            %102 = scf.if %101 -> (i1) {
              scf.yield %true : i1
            } else {
              %104 = arith.cmpf ole, %89, %cst_1 : f32
              scf.yield %104 : i1
            }
            %103 = scf.if %102 -> (i1) {
              scf.yield %true : i1
            } else {
              %104 = arith.cmpf oge, %89, %18 : f32
              scf.yield %104 : i1
            }
            scf.for %arg23 = %c-2 to %c3 step %c1 {
              %104 = arith.index_cast %arg23 : index to i32
              %105 = arith.addi %92, %104 : i32
              %106 = arith.cmpi sge, %105, %c0_i32 : i32
              %107 = arith.cmpi slt, %105, %arg6 : i32
              %108 = arith.sitofp %105 : i32 to f32
              %109 = arith.subf %85, %108 : f32
              %110 = math.absf %109 : f32
              %111 = arith.cmpf olt, %110, %cst : f32
              %112 = arith.addi %97, %104 : i32
              %113 = arith.muli %112, %arg7 : i32
              %114 = arith.addi %113, %93 : i32
              %115 = arith.addi %105, %c1_i32 : i32
              %116 = arith.sitofp %115 : i32 to f32
              %117 = arith.subf %116, %85 : f32
              %118 = arith.subf %100, %108 : f32
              scf.for %arg24 = %c-2 to %c3 step %c1 {
                %119 = arith.index_cast %arg24 : index to i32
                %120 = arith.addi %93, %119 : i32
                %121 = arith.cmpi sge, %120, %c0_i32 : i32
                %122 = arith.cmpi slt, %120, %arg7 : i32
                %123 = arith.andi %121, %122 : i1
                %124 = arith.andi %107, %123 : i1
                %125 = arith.andi %106, %124 : i1
                %126 = arith.andi %125, %111 : i1
                %127 = arith.sitofp %120 : i32 to f32
                %128 = arith.subf %89, %127 : f32
                %129 = math.absf %128 : f32
                %130 = arith.cmpf olt, %129, %cst : f32
                %131 = arith.andi %126, %130 : i1
                scf.if %131 {
                  %132 = arith.addi %114, %119 : i32
                  %133 = scf.if %103 -> (f32) {
                    scf.yield %cst_0 : f32
                  } else {
                    %137 = func.call @__nv_floorf(%85) : (f32) -> f32
                    %138 = arith.fptosi %137 : f32 to i32
                    %139 = func.call @__nv_floorf(%89) : (f32) -> f32
                    %140 = arith.fptosi %139 : f32 to i32
                    %141 = arith.addi %138, %c1_i32 : i32
                    %142 = arith.addi %140, %c1_i32 : i32
                    %143 = arith.cmpi eq, %105, %138 : i32
                    %144 = arith.cmpi eq, %120, %140 : i32
                    %145 = arith.andi %143, %144 : i1
                    %146 = scf.if %145 -> (f32) {
                      %155 = arith.addi %120, %c1_i32 : i32
                      %156 = arith.sitofp %155 : i32 to f32
                      %157 = arith.subf %156, %89 : f32
                      %158 = arith.mulf %117, %157 : f32
                      scf.yield %158 : f32
                    } else {
                      scf.yield %cst_0 : f32
                    }
                    %147 = arith.cmpi eq, %120, %142 : i32
                    %148 = arith.andi %143, %147 : i1
                    %149 = scf.if %148 -> (f32) {
                      %155 = arith.subf %99, %127 : f32
                      %156 = arith.mulf %117, %155 : f32
                      scf.yield %156 : f32
                    } else {
                      scf.yield %146 : f32
                    }
                    %150 = arith.cmpi eq, %105, %141 : i32
                    %151 = arith.andi %150, %144 : i1
                    %152 = scf.if %151 -> (f32) {
                      %155 = arith.addi %120, %c1_i32 : i32
                      %156 = arith.sitofp %155 : i32 to f32
                      %157 = arith.subf %156, %89 : f32
                      %158 = arith.mulf %118, %157 : f32
                      scf.yield %158 : f32
                    } else {
                      scf.yield %149 : f32
                    }
                    %153 = arith.andi %150, %147 : i1
                    %154 = scf.if %153 -> (f32) {
                      %155 = arith.subf %99, %127 : f32
                      %156 = arith.mulf %118, %155 : f32
                      scf.yield %156 : f32
                    } else {
                      scf.yield %152 : f32
                    }
                    scf.yield %154 : f32
                  }
                  %134 = arith.index_cast %132 : i32 to index
                  %135 = arith.mulf %133, %91 : f32
                  %136 = memref.atomic_rmw addf %135, %arg19[%134] : (f32, memref<?xf32>) -> f32
                }
              }
            }
          }
          scf.yield
        }
        scf.yield
      }
      async.yield
    }
    %12 = call @cudaGetLastError() : () -> i32
    %13 = arith.cmpi ne, %12, %c0_i32 : i32
    scf.if %13 {
      %14 = llvm.mlir.addressof @str1 : !llvm.ptr
      %15 = llvm.getelementptr %14[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<47 x i8>
      %16 = func.call @cudaGetErrorString(%12) : (i32) -> memref<?xi8>
      %17 = "polygeist.memref2pointer"(%16) : (memref<?xi8>) -> !llvm.ptr
      %18 = llvm.call @printf(%15, %17) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
    }
    return
  }
  func.func @modulated_deformable_col2im_coord_cuda(%arg0: memref<?x!llvm.struct<()>>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: memref<?xf32>, %arg21: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %cst_1 = arith.constant -1.000000e+00 : f32
    %cst_2 = arith.constant -2.000000e+00 : f32
    %true = arith.constant true
    %c-1_i32 = arith.constant -1 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c512 = arith.constant 512 : index
    %c511_i32 = arith.constant 511 : i32
    %c0_i32 = arith.constant 0 : i32
    %c512_i32 = arith.constant 512 : i32
    %c2_i32 = arith.constant 2 : i32
    %0 = arith.muli %arg5, %arg9 : i32
    %1 = arith.muli %0, %arg10 : i32
    %2 = arith.muli %1, %c2_i32 : i32
    %3 = arith.muli %2, %arg11 : i32
    %4 = arith.muli %3, %arg12 : i32
    %5 = arith.muli %4, %arg19 : i32
    %6 = arith.muli %arg6, %arg11 : i32
    %7 = arith.muli %6, %arg12 : i32
    %8 = arith.divsi %7, %arg19 : i32
    %9 = arith.muli %arg11, %c2_i32 : i32
    %10 = arith.muli %9, %arg12 : i32
    %11 = arith.muli %10, %arg19 : i32
    %12 = arith.addi %5, %c511_i32 : i32
    %13 = arith.divsi %12, %c512_i32 : i32
    %14 = arith.index_cast %13 : i32 to index
    %15 = "polygeist.memref2pointer"(%arg0) : (memref<?x!llvm.struct<()>>) -> !llvm.ptr
    %16 = "polygeist.pointer2memref"(%15) : (!llvm.ptr) -> memref<?xi8>
    %17 = "polygeist.stream2token"(%16) : (memref<?xi8>) -> !async.token
    %token = async.execute [%17] {
      %20 = arith.muli %arg11, %arg12 : i32
      %21 = arith.index_cast %8 : i32 to index
      %22 = arith.index_cast %20 : i32 to index
      %23 = arith.muli %13, %c512_i32 : i32
      %24 = arith.index_cast %5 : i32 to index
      %25 = arith.index_cast %23 : i32 to index
      %26 = arith.sitofp %arg7 : i32 to f32
      %27 = arith.sitofp %arg8 : i32 to f32
      %28 = arith.addi %arg8, %c-1_i32 : i32
      %29 = arith.addi %arg7, %c-1_i32 : i32
      scf.parallel (%arg22) = (%c0) to (%14) step (%c1) {
        "polygeist.noop"(%arg22, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
        %30 = arith.index_cast %arg22 : index to i32
        %31 = arith.muli %30, %c512_i32 : i32
        scf.parallel (%arg23) = (%c0) to (%c512) step (%c1) {
          "polygeist.noop"(%arg23, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
          %32 = arith.index_cast %arg23 : index to i32
          %33 = arith.addi %31, %32 : i32
          %34 = arith.index_cast %33 : i32 to index
          scf.for %arg24 = %34 to %24 step %25 {
            %35 = arith.subi %arg24, %34 : index
            %36 = arith.divui %35, %25 : index
            %37 = arith.muli %36, %25 : index
            %38 = arith.addi %34, %37 : index
            %39 = arith.index_cast %38 : index to i32
            %40 = arith.remsi %39, %arg10 : i32
            %41 = arith.divsi %39, %arg10 : i32
            %42 = arith.remsi %41, %arg9 : i32
            %43 = arith.divsi %41, %arg9 : i32
            %44 = arith.remsi %43, %11 : i32
            %45 = arith.divsi %43, %11 : i32
            %46 = arith.divsi %44, %10 : i32
            %47 = arith.muli %46, %8 : i32
            %48 = arith.muli %47, %arg5 : i32
            %49 = arith.muli %48, %arg10 : i32
            %50 = arith.muli %49, %arg9 : i32
            %51 = arith.index_cast %50 : i32 to index
            %52 = arith.muli %45, %arg19 : i32
            %53 = arith.addi %52, %46 : i32
            %54 = arith.muli %53, %8 : i32
            %55 = arith.divsi %54, %arg11 : i32
            %56 = arith.divsi %55, %arg12 : i32
            %57 = arith.muli %56, %arg7 : i32
            %58 = arith.muli %57, %arg8 : i32
            %59 = arith.index_cast %58 : i32 to index
            %60 = arith.muli %53, %c2_i32 : i32
            %61 = arith.muli %60, %arg11 : i32
            %62 = arith.muli %61, %arg12 : i32
            %63 = arith.muli %62, %arg9 : i32
            %64 = arith.muli %63, %arg10 : i32
            %65 = arith.index_cast %64 : i32 to index
            %66 = arith.muli %53, %arg11 : i32
            %67 = arith.muli %66, %arg12 : i32
            %68 = arith.muli %67, %arg9 : i32
            %69 = arith.muli %68, %arg10 : i32
            %70 = arith.index_cast %69 : i32 to index
            %71 = arith.muli %46, %c2_i32 : i32
            %72 = arith.muli %71, %arg11 : i32
            %73 = arith.muli %72, %arg12 : i32
            %74 = arith.subi %44, %73 : i32
            %75 = arith.divsi %74, %c2_i32 : i32
            %76 = arith.index_cast %75 : i32 to index
            %77 = arith.remsi %74, %c2_i32 : i32
            %78 = arith.cmpi eq, %77, %c0_i32 : i32
            %79 = arith.cmpi eq, %77, %c1_i32 : i32
            %80:2 = scf.for %arg25 = %76 to %21 step %22 iter_args(%arg26 = %cst_0, %arg27 = %cst_0) -> (f32, f32) {
              %81 = arith.subi %arg25, %76 : index
              %82 = arith.divui %81, %22 : index
              %83 = arith.index_cast %82 : index to i32
              %84 = arith.muli %82, %22 : index
              %85 = arith.addi %76, %84 : index
              %86 = arith.index_cast %85 : index to i32
              %87 = arith.muli %86, %arg5 : i32
              %88 = arith.addi %87, %45 : i32
              %89 = arith.muli %88, %arg9 : i32
              %90 = arith.addi %89, %42 : i32
              %91 = arith.muli %90, %arg10 : i32
              %92 = arith.addi %91, %40 : i32
              %93 = arith.divsi %92, %arg10 : i32
              %94 = arith.divsi %93, %arg9 : i32
              %95 = arith.divsi %94, %arg5 : i32
              %96 = arith.remsi %95, %arg12 : i32
              %97 = arith.divsi %95, %arg12 : i32
              %98 = arith.remsi %97, %arg11 : i32
              %99 = arith.remsi %92, %arg10 : i32
              %100 = arith.remsi %93, %arg9 : i32
              %101 = arith.muli %99, %arg16 : i32
              %102 = arith.subi %101, %arg14 : i32
              %103 = arith.muli %100, %arg15 : i32
              %104 = arith.subi %103, %arg13 : i32
              %105 = arith.muli %98, %arg12 : i32
              %106 = arith.addi %105, %96 : i32
              %107 = arith.muli %106, %c2_i32 : i32
              %108 = arith.muli %107, %arg9 : i32
              %109 = arith.addi %108, %100 : i32
              %110 = arith.muli %109, %arg10 : i32
              %111 = arith.addi %110, %99 : i32
              %112 = arith.addi %107, %c1_i32 : i32
              %113 = arith.muli %112, %arg9 : i32
              %114 = arith.addi %113, %100 : i32
              %115 = arith.muli %114, %arg10 : i32
              %116 = arith.addi %115, %99 : i32
              %117 = arith.muli %106, %arg9 : i32
              %118 = arith.addi %117, %100 : i32
              %119 = arith.muli %118, %arg10 : i32
              %120 = arith.addi %119, %99 : i32
              %121 = arith.index_cast %111 : i32 to index
              %122 = arith.addi %121, %65 : index
              %123 = memref.load %arg3[%122] : memref<?xf32>
              %124 = arith.index_cast %116 : i32 to index
              %125 = arith.addi %124, %65 : index
              %126 = memref.load %arg3[%125] : memref<?xf32>
              %127 = arith.index_cast %120 : i32 to index
              %128 = arith.addi %127, %70 : index
              %129 = memref.load %arg4[%128] : memref<?xf32>
              %130 = arith.muli %98, %arg17 : i32
              %131 = arith.addi %104, %130 : i32
              %132 = arith.sitofp %131 : i32 to f32
              %133 = arith.addf %132, %123 : f32
              %134 = arith.muli %96, %arg18 : i32
              %135 = arith.addi %102, %134 : i32
              %136 = arith.sitofp %135 : i32 to f32
              %137 = arith.addf %136, %126 : f32
              %138 = arith.cmpf ole, %133, %cst_1 : f32
              %139 = scf.if %138 -> (i1) {
                scf.yield %true : i1
              } else {
                %160 = arith.cmpf ole, %137, %cst_1 : f32
                scf.yield %160 : i1
              }
              %140 = scf.if %139 -> (i1) {
                scf.yield %true : i1
              } else {
                %160 = arith.cmpf oge, %133, %26 : f32
                scf.yield %160 : i1
              }
              %141 = scf.if %140 -> (i1) {
                scf.yield %true : i1
              } else {
                %160 = arith.cmpf oge, %137, %27 : f32
                scf.yield %160 : i1
              }
              %142 = arith.select %141, %cst_2, %137 : f32
              %143 = arith.select %141, %cst_2, %133 : f32
              %144 = scf.if %141 -> (f32) {
                scf.yield %arg26 : f32
              } else {
                %160 = arith.index_cast %92 : i32 to index
                %161 = arith.addi %160, %51 : index
                %162 = memref.load %arg1[%161] : memref<?xf32>
                %163 = arith.muli %83, %arg7 : i32
                %164 = arith.muli %163, %arg8 : i32
                %165 = arith.index_cast %164 : i32 to index
                %166 = arith.addi %165, %59 : index
                %167 = func.call @__nv_floorf(%133) : (f32) -> f32
                %168 = arith.fptosi %167 : f32 to i32
                %169 = arith.muli %168, %arg8 : i32
                %170 = arith.index_cast %169 : i32 to index
                %171 = func.call @__nv_floorf(%137) : (f32) -> f32
                %172 = arith.fptosi %171 : f32 to i32
                %173 = arith.index_cast %172 : i32 to index
                %174 = arith.addi %168, %c1_i32 : i32
                %175 = arith.muli %174, %arg8 : i32
                %176 = arith.index_cast %175 : i32 to index
                %177 = arith.addi %172, %c1_i32 : i32
                %178 = arith.sitofp %168 : i32 to f32
                %179 = arith.subf %133, %178 : f32
                %180 = arith.sitofp %172 : i32 to f32
                %181 = arith.subf %137, %180 : f32
                %182 = arith.subf %cst, %179 : f32
                %183 = arith.subf %cst, %181 : f32
                %184 = arith.cmpi sge, %168, %c0_i32 : i32
                %185 = arith.cmpi sge, %172, %c0_i32 : i32
                %186 = arith.andi %184, %185 : i1
                %187 = scf.if %186 -> (f32) {
                  %209 = arith.addi %170, %173 : index
                  %210 = arith.addi %209, %166 : index
                  %211 = memref.load %arg2[%210] : memref<?xf32>
                  scf.yield %211 : f32
                } else {
                  scf.yield %cst_0 : f32
                }
                %188 = arith.cmpi sle, %177, %28 : i32
                %189 = arith.andi %184, %188 : i1
                %190 = scf.if %189 -> (f32) {
                  %209 = arith.addi %170, %173 : index
                  %210 = arith.addi %209, %c1 : index
                  %211 = arith.addi %210, %166 : index
                  %212 = memref.load %arg2[%211] : memref<?xf32>
                  scf.yield %212 : f32
                } else {
                  scf.yield %cst_0 : f32
                }
                %191 = arith.cmpi sle, %174, %29 : i32
                %192 = arith.andi %191, %185 : i1
                %193 = scf.if %192 -> (f32) {
                  %209 = arith.addi %176, %173 : index
                  %210 = arith.addi %209, %166 : index
                  %211 = memref.load %arg2[%210] : memref<?xf32>
                  scf.yield %211 : f32
                } else {
                  scf.yield %cst_0 : f32
                }
                %194 = arith.andi %191, %188 : i1
                %195 = scf.if %194 -> (f32) {
                  %209 = arith.addi %176, %173 : index
                  %210 = arith.addi %209, %c1 : index
                  %211 = arith.addi %210, %166 : index
                  %212 = memref.load %arg2[%211] : memref<?xf32>
                  scf.yield %212 : f32
                } else {
                  scf.yield %cst_0 : f32
                }
                %196 = arith.mulf %182, %183 : f32
                %197 = arith.mulf %182, %181 : f32
                %198 = arith.mulf %179, %183 : f32
                %199 = arith.mulf %179, %181 : f32
                %200 = arith.mulf %196, %187 : f32
                %201 = arith.mulf %197, %190 : f32
                %202 = arith.addf %200, %201 : f32
                %203 = arith.mulf %198, %193 : f32
                %204 = arith.addf %202, %203 : f32
                %205 = arith.mulf %199, %195 : f32
                %206 = arith.addf %204, %205 : f32
                %207 = arith.mulf %162, %206 : f32
                %208 = arith.addf %arg26, %207 : f32
                scf.yield %208 : f32
              }
              %145 = arith.muli %83, %arg7 : i32
              %146 = arith.muli %145, %arg8 : i32
              %147 = arith.index_cast %146 : i32 to index
              %148 = arith.addi %147, %59 : index
              %149 = arith.cmpf ole, %143, %cst_1 : f32
              %150 = scf.if %149 -> (i1) {
                scf.yield %true : i1
              } else {
                %160 = arith.cmpf oge, %143, %26 : f32
                scf.yield %160 : i1
              }
              %151 = scf.if %150 -> (i1) {
                scf.yield %true : i1
              } else {
                %160 = arith.cmpf ole, %142, %cst_1 : f32
                scf.yield %160 : i1
              }
              %152 = scf.if %151 -> (i1) {
                scf.yield %true : i1
              } else {
                %160 = arith.cmpf oge, %142, %27 : f32
                scf.yield %160 : i1
              }
              %153 = scf.if %152 -> (f32) {
                scf.yield %cst_0 : f32
              } else {
                %160 = func.call @__nv_floorf(%143) : (f32) -> f32
                %161 = arith.fptosi %160 : f32 to i32
                %162 = arith.cmpi sge, %161, %c0_i32 : i32
                %163 = func.call @__nv_floorf(%142) : (f32) -> f32
                %164 = arith.fptosi %163 : f32 to i32
                %165 = arith.cmpi sge, %164, %c0_i32 : i32
                %166 = arith.addi %161, %c1_i32 : i32
                %167 = arith.addi %164, %c1_i32 : i32
                %168 = scf.if %78 -> (f32) {
                  %169 = arith.andi %162, %165 : i1
                  %170 = scf.if %169 -> (f32) {
                    %179 = arith.sitofp %167 : i32 to f32
                    %180 = arith.subf %179, %142 : f32
                    %181 = arith.mulf %180, %cst_1 : f32
                    %182 = arith.muli %161, %arg8 : i32
                    %183 = arith.addi %182, %164 : i32
                    %184 = arith.index_cast %183 : i32 to index
                    %185 = arith.addi %184, %148 : index
                    %186 = memref.load %arg2[%185] : memref<?xf32>
                    %187 = arith.mulf %181, %186 : f32
                    %188 = arith.addf %187, %cst_0 : f32
                    scf.yield %188 : f32
                  } else {
                    scf.yield %cst_0 : f32
                  }
                  %171 = arith.cmpi sle, %167, %28 : i32
                  %172 = arith.andi %162, %171 : i1
                  %173 = scf.if %172 -> (f32) {
                    %179 = arith.sitofp %164 : i32 to f32
                    %180 = arith.subf %142, %179 : f32
                    %181 = arith.mulf %180, %cst_1 : f32
                    %182 = arith.muli %161, %arg8 : i32
                    %183 = arith.addi %182, %167 : i32
                    %184 = arith.index_cast %183 : i32 to index
                    %185 = arith.addi %184, %148 : index
                    %186 = memref.load %arg2[%185] : memref<?xf32>
                    %187 = arith.mulf %181, %186 : f32
                    %188 = arith.addf %170, %187 : f32
                    scf.yield %188 : f32
                  } else {
                    scf.yield %170 : f32
                  }
                  %174 = arith.cmpi sle, %166, %29 : i32
                  %175 = arith.andi %174, %165 : i1
                  %176 = scf.if %175 -> (f32) {
                    %179 = arith.sitofp %167 : i32 to f32
                    %180 = arith.subf %179, %142 : f32
                    %181 = arith.muli %166, %arg8 : i32
                    %182 = arith.addi %181, %164 : i32
                    %183 = arith.index_cast %182 : i32 to index
                    %184 = arith.addi %183, %148 : index
                    %185 = memref.load %arg2[%184] : memref<?xf32>
                    %186 = arith.mulf %180, %185 : f32
                    %187 = arith.addf %173, %186 : f32
                    scf.yield %187 : f32
                  } else {
                    scf.yield %173 : f32
                  }
                  %177 = arith.andi %174, %171 : i1
                  %178 = scf.if %177 -> (f32) {
                    %179 = arith.sitofp %164 : i32 to f32
                    %180 = arith.subf %142, %179 : f32
                    %181 = arith.muli %166, %arg8 : i32
                    %182 = arith.addi %181, %167 : i32
                    %183 = arith.index_cast %182 : i32 to index
                    %184 = arith.addi %183, %148 : index
                    %185 = memref.load %arg2[%184] : memref<?xf32>
                    %186 = arith.mulf %180, %185 : f32
                    %187 = arith.addf %176, %186 : f32
                    scf.yield %187 : f32
                  } else {
                    scf.yield %176 : f32
                  }
                  scf.yield %178 : f32
                } else {
                  %169 = scf.if %79 -> (f32) {
                    %170 = arith.andi %162, %165 : i1
                    %171 = scf.if %170 -> (f32) {
                      %180 = arith.sitofp %166 : i32 to f32
                      %181 = arith.subf %180, %143 : f32
                      %182 = arith.mulf %181, %cst_1 : f32
                      %183 = arith.muli %161, %arg8 : i32
                      %184 = arith.addi %183, %164 : i32
                      %185 = arith.index_cast %184 : i32 to index
                      %186 = arith.addi %185, %148 : index
                      %187 = memref.load %arg2[%186] : memref<?xf32>
                      %188 = arith.mulf %182, %187 : f32
                      %189 = arith.addf %188, %cst_0 : f32
                      scf.yield %189 : f32
                    } else {
                      scf.yield %cst_0 : f32
                    }
                    %172 = arith.cmpi sle, %167, %28 : i32
                    %173 = arith.andi %162, %172 : i1
                    %174 = scf.if %173 -> (f32) {
                      %180 = arith.sitofp %166 : i32 to f32
                      %181 = arith.subf %180, %143 : f32
                      %182 = arith.muli %161, %arg8 : i32
                      %183 = arith.addi %182, %167 : i32
                      %184 = arith.index_cast %183 : i32 to index
                      %185 = arith.addi %184, %148 : index
                      %186 = memref.load %arg2[%185] : memref<?xf32>
                      %187 = arith.mulf %181, %186 : f32
                      %188 = arith.addf %171, %187 : f32
                      scf.yield %188 : f32
                    } else {
                      scf.yield %171 : f32
                    }
                    %175 = arith.cmpi sle, %166, %29 : i32
                    %176 = arith.andi %175, %165 : i1
                    %177 = scf.if %176 -> (f32) {
                      %180 = arith.sitofp %161 : i32 to f32
                      %181 = arith.subf %143, %180 : f32
                      %182 = arith.mulf %181, %cst_1 : f32
                      %183 = arith.muli %166, %arg8 : i32
                      %184 = arith.addi %183, %164 : i32
                      %185 = arith.index_cast %184 : i32 to index
                      %186 = arith.addi %185, %148 : index
                      %187 = memref.load %arg2[%186] : memref<?xf32>
                      %188 = arith.mulf %182, %187 : f32
                      %189 = arith.addf %174, %188 : f32
                      scf.yield %189 : f32
                    } else {
                      scf.yield %174 : f32
                    }
                    %178 = arith.andi %175, %172 : i1
                    %179 = scf.if %178 -> (f32) {
                      %180 = arith.sitofp %161 : i32 to f32
                      %181 = arith.subf %143, %180 : f32
                      %182 = arith.muli %166, %arg8 : i32
                      %183 = arith.addi %182, %167 : i32
                      %184 = arith.index_cast %183 : i32 to index
                      %185 = arith.addi %184, %148 : index
                      %186 = memref.load %arg2[%185] : memref<?xf32>
                      %187 = arith.mulf %181, %186 : f32
                      %188 = arith.addf %177, %187 : f32
                      scf.yield %188 : f32
                    } else {
                      scf.yield %177 : f32
                    }
                    scf.yield %179 : f32
                  } else {
                    scf.yield %cst_0 : f32
                  }
                  scf.yield %169 : f32
                }
                scf.yield %168 : f32
              }
              %154 = arith.index_cast %92 : i32 to index
              %155 = arith.addi %154, %51 : index
              %156 = memref.load %arg1[%155] : memref<?xf32>
              %157 = arith.mulf %153, %156 : f32
              %158 = arith.mulf %157, %129 : f32
              %159 = arith.addf %arg27, %158 : f32
              scf.yield %144, %159 : f32, f32
            }
            memref.store %80#1, %arg20[%38] : memref<?xf32>
            scf.if %78 {
              %81 = arith.addi %67, %75 : i32
              %82 = arith.muli %81, %arg9 : i32
              %83 = arith.addi %82, %42 : i32
              %84 = arith.muli %83, %arg10 : i32
              %85 = arith.addi %84, %40 : i32
              %86 = arith.index_cast %85 : i32 to index
              memref.store %80#0, %arg21[%86] : memref<?xf32>
            }
          }
          scf.yield
        }
        scf.yield
      }
      async.yield
    }
    %18 = call @cudaGetLastError() : () -> i32
    %19 = arith.cmpi ne, %18, %c0_i32 : i32
    scf.if %19 {
      %20 = llvm.mlir.addressof @str2 : !llvm.ptr
      %21 = llvm.getelementptr %20[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<53 x i8>
      %22 = func.call @cudaGetErrorString(%18) : (i32) -> memref<?xi8>
      %23 = "polygeist.memref2pointer"(%22) : (memref<?xi8>) -> !llvm.ptr
      %24 = llvm.call @printf(%21, %23) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
    }
    return
  }
  func.func @launch_hecbench_master_deformable_im2col_f32(%arg0: i32, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: memref<?xf32>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c511_i32 = arith.constant 511 : i32
    %c512_i32 = arith.constant 512 : i32
    %0 = arith.addi %arg0, %c511_i32 : i32
    %1 = arith.divsi %0, %c512_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    scf.parallel (%arg21) = (%c0) to (%2) step (%c1) {
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %4 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %5 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      %6 = tt.make_ptr {tile.source_arg = 20 : i32} : <f32>
      func.call @launch_hecbench_master_deformable_im2col_f32_block(%arg0, %3, %4, %5, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14, %arg15, %arg16, %arg17, %arg18, %arg19, %6) : (i32, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, !tt.ptr<f32>) -> ()
      scf.yield
    }
    return
  }
  func.func @launch_hecbench_master_deformable_im2col_f32_block(%arg0: i32, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: !tt.ptr<f32>) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 512>, tile.block_threads = 512 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_deformable_im2col_f32} {
    %c512_i32 = arith.constant 512 : i32
    %c511_i32 = arith.constant 511 : i32
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant -1.000000e+00 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.addi %arg0, %c511_i32 : i32
    %2 = arith.divsi %1, %c512_i32 : i32
    %3 = arith.index_cast %arg6 : i32 to index
    %4 = arith.muli %2, %c512_i32 : i32
    %5 = arith.index_cast %arg0 : i32 to index
    %6 = arith.index_cast %4 : i32 to index
    %7 = arith.index_cast %arg7 : i32 to index
    %8 = arith.sitofp %arg4 : i32 to f32
    %9 = arith.sitofp %arg5 : i32 to f32
    %10 = arith.muli %arg18, %arg19 : i32
    %11 = arith.index_cast %10 : i32 to index
    %12 = arith.addi %arg5, %c-1_i32 : i32
    %13 = arith.addi %arg4, %c-1_i32 : i32
    %14 = arith.muli %0, %c512_i32 : i32
    %15 = tt.make_range 0 to 512 : tensor<512xindex>
    %16 = arith.index_cast %15 : tensor<512xindex> to tensor<512xi32>
    %17 = tt.splat %14 : i32 -> tensor<512xi32>
    %18 = arith.addi %17, %16 : tensor<512xi32>
    %19 = arith.index_cast %18 : tensor<512xi32> to tensor<512xindex>
    %20 = tt.splat %c0 : index -> tensor<512xindex>
    %21 = arith.addi %19, %20 : tensor<512xindex>
    %22 = tt.splat %5 : index -> tensor<512xindex>
    %23 = arith.cmpi slt, %21, %22 : tensor<512xindex>
    %24 = tt.splat %6 : index -> tensor<512xindex>
    %25 = arith.divui %20, %24 : tensor<512xindex>
    %26 = arith.muli %25, %24 : tensor<512xindex>
    %27 = arith.addi %19, %26 : tensor<512xindex>
    %28 = arith.index_cast %27 : tensor<512xindex> to tensor<512xi32>
    %29 = tt.splat %arg19 : i32 -> tensor<512xi32>
    %30 = arith.remsi %28, %29 : tensor<512xi32>
    %31 = arith.divsi %28, %29 : tensor<512xi32>
    %32 = tt.splat %arg18 : i32 -> tensor<512xi32>
    %33 = arith.remsi %31, %32 : tensor<512xi32>
    %34 = arith.divsi %31, %32 : tensor<512xi32>
    %35 = tt.splat %arg16 : i32 -> tensor<512xi32>
    %36 = arith.divsi %34, %35 : tensor<512xi32>
    %37 = tt.splat %arg15 : i32 -> tensor<512xi32>
    %38 = arith.remsi %36, %37 : tensor<512xi32>
    %39 = arith.remsi %34, %35 : tensor<512xi32>
    %40 = tt.splat %arg6 : i32 -> tensor<512xi32>
    %41 = arith.muli %39, %40 : tensor<512xi32>
    %42 = tt.splat %arg7 : i32 -> tensor<512xi32>
    %43 = arith.muli %41, %42 : tensor<512xi32>
    %44 = tt.splat %arg14 : i32 -> tensor<512xi32>
    %45 = arith.divsi %39, %44 : tensor<512xi32>
    %46 = tt.splat %arg10 : i32 -> tensor<512xi32>
    %47 = arith.muli %33, %46 : tensor<512xi32>
    %48 = tt.splat %arg8 : i32 -> tensor<512xi32>
    %49 = arith.subi %47, %48 : tensor<512xi32>
    %50 = tt.splat %arg11 : i32 -> tensor<512xi32>
    %51 = arith.muli %30, %50 : tensor<512xi32>
    %52 = tt.splat %arg9 : i32 -> tensor<512xi32>
    %53 = arith.subi %51, %52 : tensor<512xi32>
    %54 = arith.muli %38, %35 : tensor<512xi32>
    %55 = arith.muli %54, %42 : tensor<512xi32>
    %56 = arith.muli %55, %40 : tensor<512xi32>
    %57 = arith.addi %56, %43 : tensor<512xi32>
    %58 = arith.muli %57, %32 : tensor<512xi32>
    %59 = arith.addi %58, %33 : tensor<512xi32>
    %60 = arith.muli %59, %29 : tensor<512xi32>
    %61 = arith.index_cast %60 : tensor<512xi32> to tensor<512xindex>
    %62 = arith.index_cast %30 : tensor<512xi32> to tensor<512xindex>
    %63 = arith.addi %62, %61 : tensor<512xindex>
    %64 = tt.addptr %arg20, %63 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
    %65 = arith.addi %54, %39 : tensor<512xi32>
    %66 = tt.splat %arg4 : i32 -> tensor<512xi32>
    %67 = arith.muli %65, %66 : tensor<512xi32>
    %68 = tt.splat %arg5 : i32 -> tensor<512xi32>
    %69 = arith.muli %67, %68 : tensor<512xi32>
    %70 = arith.index_cast %69 : tensor<512xi32> to tensor<512xindex>
    %71 = tt.splat %arg17 : i32 -> tensor<512xi32>
    %72 = arith.muli %38, %71 : tensor<512xi32>
    %73 = arith.addi %72, %45 : tensor<512xi32>
    %74 = tt.splat %c2_i32 : i32 -> tensor<512xi32>
    %75 = arith.muli %73, %74 : tensor<512xi32>
    %76 = arith.muli %75, %40 : tensor<512xi32>
    %77 = arith.muli %76, %42 : tensor<512xi32>
    %78 = arith.muli %77, %32 : tensor<512xi32>
    %79 = arith.muli %78, %29 : tensor<512xi32>
    %80 = arith.index_cast %79 : tensor<512xi32> to tensor<512xindex>
    %81 = arith.muli %73, %40 : tensor<512xi32>
    %82 = arith.muli %81, %42 : tensor<512xi32>
    %83 = arith.muli %82, %32 : tensor<512xi32>
    %84 = arith.muli %83, %29 : tensor<512xi32>
    %85 = arith.index_cast %84 : tensor<512xi32> to tensor<512xindex>
    %86 = scf.for %arg21 = %c0 to %3 step %c1 iter_args(%arg22 = %64) -> (tensor<512x!tt.ptr<f32>>) {
      %87 = arith.index_cast %arg21 : index to i32
      %88 = arith.muli %87, %arg7 : i32
      %89 = arith.muli %87, %arg12 : i32
      %90 = tt.splat %89 : i32 -> tensor<512xi32>
      %91 = arith.addi %49, %90 : tensor<512xi32>
      %92 = arith.sitofp %91 : tensor<512xi32> to tensor<512xf32>
      %93 = scf.for %arg23 = %c0 to %7 step %c1 iter_args(%arg24 = %arg22) -> (tensor<512x!tt.ptr<f32>>) {
        %95 = arith.index_cast %arg23 : index to i32
        %96 = arith.addi %88, %95 : i32
        %97 = arith.muli %96, %c2_i32 : i32
        %98 = arith.muli %97, %arg18 : i32
        %99 = tt.splat %98 : i32 -> tensor<512xi32>
        %100 = arith.addi %99, %33 : tensor<512xi32>
        %101 = arith.muli %100, %29 : tensor<512xi32>
        %102 = arith.addi %101, %30 : tensor<512xi32>
        %103 = arith.addi %97, %c1_i32 : i32
        %104 = arith.muli %103, %arg18 : i32
        %105 = tt.splat %104 : i32 -> tensor<512xi32>
        %106 = arith.addi %105, %33 : tensor<512xi32>
        %107 = arith.muli %106, %29 : tensor<512xi32>
        %108 = arith.addi %107, %30 : tensor<512xi32>
        %109 = arith.muli %96, %arg18 : i32
        %110 = tt.splat %109 : i32 -> tensor<512xi32>
        %111 = arith.addi %110, %33 : tensor<512xi32>
        %112 = arith.muli %111, %29 : tensor<512xi32>
        %113 = arith.addi %112, %30 : tensor<512xi32>
        %114 = arith.index_cast %102 : tensor<512xi32> to tensor<512xindex>
        %115 = arith.addi %114, %80 : tensor<512xindex>
        %116 = tt.addptr %arg2, %115 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %117 = tt.load %116 mask %23 : tensor<512xi1> : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %118 = arith.index_cast %108 : tensor<512xi32> to tensor<512xindex>
        %119 = arith.addi %118, %80 : tensor<512xindex>
        %120 = tt.addptr %arg2, %119 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %121 = tt.load %120 mask %23 : tensor<512xi1> : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %122 = arith.index_cast %113 : tensor<512xi32> to tensor<512xindex>
        %123 = arith.addi %122, %85 : tensor<512xindex>
        %124 = tt.addptr %arg3, %123 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %125 = tt.load %124 mask %23 : tensor<512xi1> : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %126 = arith.addf %92, %117 : tensor<512xf32>
        %127 = arith.muli %95, %arg13 : i32
        %128 = tt.splat %127 : i32 -> tensor<512xi32>
        %129 = arith.addi %53, %128 : tensor<512xi32>
        %130 = arith.sitofp %129 : tensor<512xi32> to tensor<512xf32>
        %131 = arith.addf %130, %121 : tensor<512xf32>
        %132 = tt.splat %cst : f32 -> tensor<512xf32>
        %133 = arith.cmpf ogt, %126, %132 : tensor<512xf32>
        %134 = arith.cmpf ogt, %131, %132 : tensor<512xf32>
        %135 = tt.splat %8 : f32 -> tensor<512xf32>
        %136 = arith.cmpf olt, %126, %135 : tensor<512xf32>
        %137 = tt.splat %9 : f32 -> tensor<512xf32>
        %138 = arith.cmpf olt, %131, %137 : tensor<512xf32>
        %139 = arith.andi %136, %138 : tensor<512xi1>
        %140 = arith.andi %134, %139 : tensor<512xi1>
        %141 = arith.andi %133, %140 : tensor<512xi1>
        %142 = arith.andi %23, %141 : tensor<512xi1>
        %143 = math.floor %126 : tensor<512xf32>
        %144 = arith.fptosi %143 : tensor<512xf32> to tensor<512xi32>
        %145 = arith.muli %144, %68 : tensor<512xi32>
        %146 = arith.index_cast %145 : tensor<512xi32> to tensor<512xindex>
        %147 = math.floor %131 : tensor<512xf32>
        %148 = arith.fptosi %147 : tensor<512xf32> to tensor<512xi32>
        %149 = arith.index_cast %148 : tensor<512xi32> to tensor<512xindex>
        %150 = tt.splat %c1_i32 : i32 -> tensor<512xi32>
        %151 = arith.addi %144, %150 : tensor<512xi32>
        %152 = arith.muli %151, %68 : tensor<512xi32>
        %153 = arith.index_cast %152 : tensor<512xi32> to tensor<512xindex>
        %154 = arith.addi %148, %150 : tensor<512xi32>
        %155 = arith.sitofp %144 : tensor<512xi32> to tensor<512xf32>
        %156 = arith.subf %126, %155 : tensor<512xf32>
        %157 = arith.sitofp %148 : tensor<512xi32> to tensor<512xf32>
        %158 = arith.subf %131, %157 : tensor<512xf32>
        %159 = tt.splat %cst_1 : f32 -> tensor<512xf32>
        %160 = arith.subf %159, %156 : tensor<512xf32>
        %161 = arith.subf %159, %158 : tensor<512xf32>
        %162 = tt.splat %c0_i32 : i32 -> tensor<512xi32>
        %163 = arith.cmpi sge, %144, %162 : tensor<512xi32>
        %164 = arith.cmpi sge, %148, %162 : tensor<512xi32>
        %165 = arith.andi %163, %164 : tensor<512xi1>
        %166 = arith.andi %142, %165 : tensor<512xi1>
        %167 = arith.addi %146, %149 : tensor<512xindex>
        %168 = arith.addi %167, %70 : tensor<512xindex>
        %169 = tt.addptr %arg1, %168 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %170 = tt.load %169 mask %166 : tensor<512xi1> : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %171 = tt.splat %cst_0 : f32 -> tensor<512xf32>
        %172 = arith.select %165, %170, %171 : tensor<512xi1>, tensor<512xf32>
        %173 = tt.splat %12 : i32 -> tensor<512xi32>
        %174 = arith.cmpi sle, %154, %173 : tensor<512xi32>
        %175 = arith.andi %163, %174 : tensor<512xi1>
        %176 = arith.andi %142, %175 : tensor<512xi1>
        %177 = tt.splat %c1 : index -> tensor<512xindex>
        %178 = arith.addi %167, %177 : tensor<512xindex>
        %179 = arith.addi %178, %70 : tensor<512xindex>
        %180 = tt.addptr %arg1, %179 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %181 = tt.load %180 mask %176 : tensor<512xi1> : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %182 = arith.select %175, %181, %171 : tensor<512xi1>, tensor<512xf32>
        %183 = tt.splat %13 : i32 -> tensor<512xi32>
        %184 = arith.cmpi sle, %151, %183 : tensor<512xi32>
        %185 = arith.andi %184, %164 : tensor<512xi1>
        %186 = arith.andi %142, %185 : tensor<512xi1>
        %187 = arith.addi %153, %149 : tensor<512xindex>
        %188 = arith.addi %187, %70 : tensor<512xindex>
        %189 = tt.addptr %arg1, %188 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %190 = tt.load %189 mask %186 : tensor<512xi1> : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %191 = arith.select %185, %190, %171 : tensor<512xi1>, tensor<512xf32>
        %192 = arith.andi %184, %174 : tensor<512xi1>
        %193 = arith.andi %142, %192 : tensor<512xi1>
        %194 = arith.addi %187, %177 : tensor<512xindex>
        %195 = arith.addi %194, %70 : tensor<512xindex>
        %196 = tt.addptr %arg1, %195 : !tt.ptr<f32>, tensor<512xindex> -> tensor<512x!tt.ptr<f32>>
        %197 = tt.load %196 mask %193 : tensor<512xi1> : tensor<512x!tt.ptr<f32>> -> tensor<512xf32>
        %198 = arith.select %192, %197, %171 : tensor<512xi1>, tensor<512xf32>
        %199 = arith.mulf %160, %161 : tensor<512xf32>
        %200 = arith.mulf %160, %158 : tensor<512xf32>
        %201 = arith.mulf %156, %161 : tensor<512xf32>
        %202 = arith.mulf %156, %158 : tensor<512xf32>
        %203 = arith.mulf %199, %172 : tensor<512xf32>
        %204 = arith.mulf %200, %182 : tensor<512xf32>
        %205 = arith.addf %203, %204 : tensor<512xf32>
        %206 = arith.mulf %201, %191 : tensor<512xf32>
        %207 = arith.addf %205, %206 : tensor<512xf32>
        %208 = arith.mulf %202, %198 : tensor<512xf32>
        %209 = arith.addf %207, %208 : tensor<512xf32>
        %210 = arith.select %141, %209, %171 : tensor<512xi1>, tensor<512xf32>
        %211 = arith.mulf %210, %125 : tensor<512xf32>
        %212 = tt.addptr %arg24, %c0 : tensor<512x!tt.ptr<f32>>, index -> tensor<512x!tt.ptr<f32>>
        tt.store %212, %211 mask %23 : tensor<512xi1> : tensor<512x!tt.ptr<f32>>, tensor<512xf32>
        %213 = tt.addptr %arg24, %11 : tensor<512x!tt.ptr<f32>>, index -> tensor<512x!tt.ptr<f32>>
        %214 = arith.select %23, %213, %arg24 : tensor<512xi1>, tensor<512x!tt.ptr<f32>>
        scf.yield %214 : tensor<512x!tt.ptr<f32>>
      }
      %94 = arith.select %23, %93, %arg22 : tensor<512xi1>, tensor<512x!tt.ptr<f32>>
      scf.yield %94 : tensor<512x!tt.ptr<f32>>
    }
    return
  }
  func.func private @__nv_floorf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
