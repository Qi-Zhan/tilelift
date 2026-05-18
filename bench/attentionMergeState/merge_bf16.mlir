#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 128 + s0 - 1 >= 0)>
module {
  func.func @launch_hecbench_master_attention_merge_bf16(%arg0: memref<?xbf16>, %arg1: memref<?xbf16>, %arg2: memref<?xbf16>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i32 = arith.constant 0 : i32
    %c-8388608_i32 = arith.constant -8388608 : i32
    %cst = arith.constant 0x7F800000 : f32
    %c8 = arith.constant 8 : index
    %c0 = arith.constant 0 : index
    %c8_i32 = arith.constant 8 : i32
    %c127_i32 = arith.constant 127 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.divsi %arg8, %c8_i32 : i32
    %1 = arith.muli %arg6, %arg7 : i32
    %2 = arith.muli %1, %0 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.addi %2, %c127_i32 : i32
    %5 = arith.divsi %4, %c128_i32 : i32
    %6 = arith.index_cast %5 : i32 to index
    affine.parallel (%arg9) = (0) to (symbol(%6)) {
      "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %7 = arith.index_cast %arg9 : index to i32
      %8 = arith.muli %7, %c128_i32 : i32
      affine.parallel (%arg10) = (0) to (128) {
        "polygeist.noop"(%arg10, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %9 = arith.index_cast %arg10 : index to i32
        %10 = arith.addi %8, %9 : i32
        %11 = arith.remsi %10, %0 : i32
        %12 = arith.index_cast %11 : i32 to index
        %13 = arith.divsi %10, %0 : i32
        %14 = arith.remsi %13, %arg7 : i32
        %15 = arith.index_cast %14 : i32 to index
        %16 = arith.divsi %13, %arg7 : i32
        %17 = arith.muli %16, %arg7 : i32
        %18 = arith.index_cast %17 : i32 to index
        %19 = arith.muli %17, %arg8 : i32
        %20 = arith.index_cast %19 : i32 to index
        %21 = arith.muli %14, %arg8 : i32
        %22 = arith.index_cast %21 : i32 to index
        affine.if #set(%arg10, %arg9)[%3] {
          %23 = arith.cmpi eq, %11, %c0_i32 : i32
          %24 = arith.muli %11, %c8_i32 : i32
          %25 = arith.addi %18, %15 : index
          %26 = memref.load %arg4[%25] : memref<?xf32>
          %27 = memref.load %arg5[%25] : memref<?xf32>
          %28 = func.call @__nv_uint_as_float(%c-8388608_i32) : (i32) -> f32
          %29 = math.absf %26 : f32
          %30 = arith.cmpf oeq, %29, %cst : f32
          %31 = arith.select %30, %28, %26 : f32
          %32 = math.absf %27 : f32
          %33 = arith.cmpf oeq, %32, %cst : f32
          %34 = arith.select %33, %28, %27 : f32
          %35 = func.call @__nv_fmaxf(%31, %34) : (f32, f32) -> f32
          %36 = arith.subf %31, %35 : f32
          %37 = arith.subf %34, %35 : f32
          %38 = math.exp %36 : f32
          %39 = math.exp %37 : f32
          %40 = arith.addf %38, %39 : f32
          %41 = arith.divf %38, %40 : f32
          %42 = arith.divf %39, %40 : f32
          %43 = arith.cmpi slt, %24, %arg8 : i32
          scf.if %43 {
            %44 = arith.muli %12, %c8 : index
            affine.for %arg11 = 0 to 8 {
              %45 = arith.addi %arg11, %44 : index
              %46 = arith.addi %45, %20 : index
              %47 = arith.addi %46, %22 : index
              %48 = memref.load %arg1[%47] : memref<?xbf16>
              %49 = memref.load %arg2[%47] : memref<?xbf16>
              %50 = arith.extf %48 : bf16 to f32
              %51 = arith.extf %49 : bf16 to f32
              %52 = arith.mulf %50, %41 : f32
              %53 = arith.mulf %51, %42 : f32
              %54 = arith.addf %52, %53 : f32
              %55 = arith.truncf %54 : f32 to bf16
              memref.store %55, %arg0[%47] : memref<?xbf16>
            }
          }
          scf.if %23 {
            %44 = func.call @__nv_logf(%40) : (f32) -> f32
            %45 = arith.addf %44, %35 : f32
            memref.store %45, %arg3[%25] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_uint_as_float(i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_fmaxf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_logf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
