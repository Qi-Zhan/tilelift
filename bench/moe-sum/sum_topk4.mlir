#map = affine_map<(d0) -> ((-d0 + 13311) floordiv 1024)>
module {
  func.func @launch_hecbench_master_moe_sum_topk4_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %c12288_i32 = arith.constant 12288 : i32
    %c49152_i64 = arith.constant 49152 : i64
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%0)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %1 = arith.index_cast %block : index to i32
      %2 = arith.extui %1 : i32 to i64
      %3 = arith.muli %2, %c49152_i64 : i64
      affine.parallel (%thread) = (0) to (1024) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %elem = 0 to #map(%thread) {
          %4 = arith.muli %elem, %c1024 : index
          %5 = arith.addi %thread, %4 : index
          %6 = arith.index_cast %5 : index to i32
          %7 = arith.extsi %6 : i32 to i64
          %8 = affine.for %k = 0 to 4 iter_args(%acc = %cst) -> (f32) {
            %9 = arith.index_cast %k : index to i32
            %10 = arith.muli %9, %c12288_i32 : i32
            %11 = arith.extsi %10 : i32 to i64
            %12 = arith.addi %3, %11 : i64
            %13 = arith.addi %12, %7 : i64
            %14 = arith.index_cast %13 : i64 to index
            %15 = "polygeist.subindex"(%arg1, %14) : (memref<?xf32>, index) -> memref<?xf32>
            %16 = func.call @__nvvm_ldg_f(%15) : (memref<?xf32>) -> f32
            %17 = arith.addf %acc, %16 : f32
            affine.yield %17 : f32
          }
          affine.store %8, %arg0[%thread + %elem * 1024 + %block * 12288] : memref<?xf32>
        }
      }
    }
    return
  }
  func.func private @__nvvm_ldg_f(memref<?xf32>) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
