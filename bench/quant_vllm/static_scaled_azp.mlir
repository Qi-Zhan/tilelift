#map = affine_map<(d0) -> ((-d0 + 6160) floordiv 1024)>
module {
  func.func @launch_hecbench_master_quant_vllm_static_scaled_azp_f32(%arg0: memref<?xf32>, %arg1: memref<?xi8>, %arg2: i32, %arg3: i32, %arg4: f32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c127_i32 = arith.constant 127 : i32
    %c-128_i32 = arith.constant -128 : i32
    %cst_i32_min_f = arith.constant -2.14748365E+09 : f32
    %cst_i32_max_f = arith.constant 2.14748365E+09 : f32
    %c2147483647_i32 = arith.constant 2147483647 : i32
    %c-2147483648_i32 = arith.constant -2147483648 : i32
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg6) = (0) to (symbol(%0)) {
      "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg7) = (0) to (1024) {
        "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %arg8 = 0 to #map(%arg7) {
          %1 = affine.load %arg0[%arg7 + %arg6 * 5137 + %arg8 * 1024] : memref<?xf32>
          %2 = arith.divf %1, %arg4 : f32
          %3 = func.call @nearbyintf(%2) : (f32) -> f32
          %4 = arith.cmpf oge, %3, %cst_i32_max_f : f32
          %5 = scf.if %4 -> (i32) {
            scf.yield %c2147483647_i32 : i32
          } else {
            %11 = arith.cmpf ole, %3, %cst_i32_min_f : f32
            %12 = scf.if %11 -> (i32) {
              scf.yield %c-2147483648_i32 : i32
            } else {
              %13 = arith.fptosi %3 : f32 to i32
              scf.yield %13 : i32
            }
            scf.yield %12 : i32
          }
          %6 = arith.addi %5, %arg5 : i32
          %7 = arith.cmpi slt, %6, %c-128_i32 : i32
          %8 = arith.select %7, %c-128_i32, %6 : i32
          %9 = arith.cmpi sgt, %8, %c127_i32 : i32
          %10 = arith.select %9, %c127_i32, %8 : i32
          %11 = arith.trunci %10 : i32 to i8
          affine.store %11, %arg1[%arg7 + %arg6 * 5137 + %arg8 * 1024] : memref<?xi8>
        }
      }
    }
    return
  }
  func.func private @nearbyintf(f32) -> f32
}
