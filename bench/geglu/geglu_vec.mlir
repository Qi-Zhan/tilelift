module {
  func.func @launch_hecbench_master_geglu_vec_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i64) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c2_i64 = arith.constant 2 : i64
    %c5_i64 = arith.constant 5 : i64
    %cst = arith.constant 5.000000e-01 : f32
    %cst_0 = arith.constant 0.707106769 : f32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %0 = arith.muli %arg2, %c5_i64 : i64
    %1 = arith.divsi %0, %c2_i64 : i64
    %2 = arith.index_cast %1 : i64 to index
    affine.parallel (%arg3) = (0) to (symbol(%2)) {
      "polygeist.noop"(%arg3, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg4) = (0) to (128) {
        "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %arg5 = 0 to 2 {
          %3 = affine.apply affine_map<(d0, d1) -> (d0 * 2 + d1)>(%arg3, %arg5)
          %4 = affine.apply affine_map<(d0) -> (d0 floordiv 5)>(%3)
          %5 = affine.apply affine_map<(d0, d1) -> ((d0 mod 5) * 1024 + d1 * 8)>(%3, %arg4)
          affine.for %arg6 = 0 to 8 {
            %6 = affine.load %arg1[%arg6 + %5 + %4 * 10240] : memref<?xf32>
            %7 = affine.load %arg1[%arg6 + %5 + %4 * 10240 + 5120] : memref<?xf32>
            %8 = arith.mulf %7, %cst : f32
            %9 = arith.mulf %7, %cst_0 : f32
            %10 = func.call @__nv_erff(%9) : (f32) -> f32
            %11 = arith.addf %10, %cst_1 : f32
            %12 = arith.mulf %8, %11 : f32
            %13 = arith.mulf %6, %12 : f32
            affine.store %13, %arg0[%arg6 + %5 + %4 * 5120] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_erff(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
