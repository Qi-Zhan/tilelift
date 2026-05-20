module {
  func.func @launch_hecbench_master_geglu_vec_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c2_i64 = arith.constant 2 : i64
    %cst = arith.constant 5.000000e-01 : f32
    %cst_0 = arith.constant 0.707106769 : f32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %0 = arith.muli %arg2, %c2_i64 : i64
    %1 = arith.index_cast %0 : i64 to index
    affine.parallel (%arg3) = (0) to (symbol(%1)) {
      "polygeist.noop"(%arg3, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg4) = (0) to (160) {
        "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %arg5 = 0 to 2 {
          %2 = affine.apply affine_map<(d0, d1) -> (d0 * 2 + d1)>(%arg3, %arg5)
          %3 = affine.apply affine_map<(d0) -> (d0 floordiv 4)>(%2)
          %4 = affine.apply affine_map<(d0, d1) -> ((d0 mod 4) * 1280 + d1 * 8)>(%2, %arg4)
          affine.for %arg6 = 0 to 8 {
            %5 = affine.load %arg1[%arg6 + %4 + %3 * 10240] : memref<?xf32>
            %6 = affine.load %arg1[%arg6 + %4 + %3 * 10240 + 5120] : memref<?xf32>
            %7 = arith.mulf %6, %cst : f32
            %8 = arith.mulf %6, %cst_0 : f32
            %9 = func.call @__nv_erff(%8) : (f32) -> f32
            %10 = arith.addf %9, %cst_1 : f32
            %11 = arith.mulf %7, %10 : f32
            %12 = arith.mulf %5, %11 : f32
            affine.store %12, %arg0[%arg6 + %4 + %3 * 5120] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_erff(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
