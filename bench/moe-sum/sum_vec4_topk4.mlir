#map = affine_map<(d0) -> ((-d0 + 4095) floordiv 1024)>
module {
  func.func @launch_hecbench_master_moe_sum_vec4_topk4_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c3_i64 = arith.constant 3 : i64
    %c4_i64 = arith.constant 4 : i64
    %c1024 = arith.constant 1024 : index
    %c3072_i32 = arith.constant 3072 : i32
    %c12288_i64 = arith.constant 12288 : i64
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%0)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %1 = arith.index_cast %block : index to i32
      %2 = arith.extui %1 : i32 to i64
      %3 = arith.muli %2, %c12288_i64 : i64
      affine.parallel (%thread) = (0) to (1024) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %elem = 0 to #map(%thread) {
          %4 = arith.muli %elem, %c1024 : index
          %5 = arith.addi %thread, %4 : index
          %6 = arith.index_cast %5 : index to i32
          %7 = arith.extsi %6 : i32 to i64
          %8 = arith.muli %5, %c4 : index
          %9 = affine.for %k = 0 to 4 iter_args(%acc = %cst) -> (f32) {
            %21 = arith.index_cast %k : index to i32
            %22 = arith.muli %21, %c3072_i32 : i32
            %23 = arith.extsi %22 : i32 to i64
            %24 = arith.addi %3, %23 : i64
            %25 = arith.addi %24, %7 : i64
            %26 = arith.muli %25, %c4_i64 : i64
            %27 = arith.index_cast %26 : i64 to index
            %28 = "polygeist.subindex"(%arg1, %27) : (memref<?xf32>, index) -> memref<?xf32>
            %29 = func.call @__nvvm_ldg_f(%28) : (memref<?xf32>) -> f32
            %30 = arith.addf %acc, %29 : f32
            affine.yield %30 : f32
          }
          %10 = affine.for %k = 0 to 4 iter_args(%acc = %cst) -> (f32) {
            %21 = arith.index_cast %k : index to i32
            %22 = arith.muli %21, %c3072_i32 : i32
            %23 = arith.extsi %22 : i32 to i64
            %24 = arith.addi %3, %23 : i64
            %25 = arith.addi %24, %7 : i64
            %26 = arith.muli %25, %c4_i64 : i64
            %27 = arith.addi %26, %c1_i64 : i64
            %28 = arith.index_cast %27 : i64 to index
            %29 = "polygeist.subindex"(%arg1, %28) : (memref<?xf32>, index) -> memref<?xf32>
            %30 = func.call @__nvvm_ldg_f(%29) : (memref<?xf32>) -> f32
            %31 = arith.addf %acc, %30 : f32
            affine.yield %31 : f32
          }
          %11 = affine.for %k = 0 to 4 iter_args(%acc = %cst) -> (f32) {
            %21 = arith.index_cast %k : index to i32
            %22 = arith.muli %21, %c3072_i32 : i32
            %23 = arith.extsi %22 : i32 to i64
            %24 = arith.addi %3, %23 : i64
            %25 = arith.addi %24, %7 : i64
            %26 = arith.muli %25, %c4_i64 : i64
            %27 = arith.addi %26, %c2_i64 : i64
            %28 = arith.index_cast %27 : i64 to index
            %29 = "polygeist.subindex"(%arg1, %28) : (memref<?xf32>, index) -> memref<?xf32>
            %30 = func.call @__nvvm_ldg_f(%29) : (memref<?xf32>) -> f32
            %31 = arith.addf %acc, %30 : f32
            affine.yield %31 : f32
          }
          %12 = affine.for %k = 0 to 4 iter_args(%acc = %cst) -> (f32) {
            %21 = arith.index_cast %k : index to i32
            %22 = arith.muli %21, %c3072_i32 : i32
            %23 = arith.extsi %22 : i32 to i64
            %24 = arith.addi %3, %23 : i64
            %25 = arith.addi %24, %7 : i64
            %26 = arith.muli %25, %c4_i64 : i64
            %27 = arith.addi %26, %c3_i64 : i64
            %28 = arith.index_cast %27 : i64 to index
            %29 = "polygeist.subindex"(%arg1, %28) : (memref<?xf32>, index) -> memref<?xf32>
            %30 = func.call @__nvvm_ldg_f(%29) : (memref<?xf32>) -> f32
            %31 = arith.addf %acc, %30 : f32
            affine.yield %31 : f32
          }
          affine.store %9, %arg0[%thread * 4 + %elem * 4096 + %block * 12288] : memref<?xf32>
          affine.store %10, %arg0[%thread * 4 + %elem * 4096 + %block * 12288 + 1] : memref<?xf32>
          affine.store %11, %arg0[%thread * 4 + %elem * 4096 + %block * 12288 + 2] : memref<?xf32>
          affine.store %12, %arg0[%thread * 4 + %elem * 4096 + %block * 12288 + 3] : memref<?xf32>
        }
      }
    }
    return
  }
  func.func private @__nvvm_ldg_f(memref<?xf32>) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
