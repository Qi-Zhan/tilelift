#set = affine_set<(d0, d1) : (-d0 - d1 * 64 + 8731 >= 0)>
module {
  func.func @launch_hecbench_master_cross_entropy_loss_bwd_f16(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: memref<?xi64>, %arg4: memref<?xf16>, %arg5: memref<?xi64>, %arg6: memref<?xf16>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c64_i32 = arith.constant 64 : i32
    %c8732_i32 = arith.constant 8732 : i32
    %c0_i64 = arith.constant 0 : i64
    %c707292_i32 = arith.constant 707292 : i32
    %c0 = arith.constant 0 : index
    affine.parallel (%arg7, %arg8) = (0, 0) to (137, 128) {
      "polygeist.noop"(%arg7, %arg8, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %0 = arith.index_cast %arg8 : index to i32
      %1 = arith.index_cast %arg7 : index to i32
      %2 = arith.muli %1, %c64_i32 : i32
      %3 = arith.muli %0, %c707292_i32 : i32
      affine.parallel (%arg9) = (0) to (64) {
        "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %4 = arith.index_cast %arg9 : index to i32
        %5 = arith.addi %2, %4 : i32
        affine.if #set(%arg9, %arg7) {
          %6 = affine.load %arg3[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xi64>
          %7 = arith.trunci %6 : i64 to i32
          %8 = arith.muli %7, %c8732_i32 : i32
          %9 = arith.addi %3, %8 : i32
          %10 = arith.addi %9, %5 : i32
          %11 = affine.load %arg5[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xi64>
          %12 = arith.cmpi ne, %11, %c0_i64 : i64
          %13 = scf.if %12 -> (f16) {
            %31 = affine.load %arg1[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xf16>
            %32 = affine.load %arg2[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xf16>
            %33 = arith.addf %31, %32 : f16
            %34 = arith.negf %33 : f16
            scf.yield %34 : f16
          } else {
            %31 = affine.load %arg1[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xf16>
            %32 = arith.negf %31 : f16
            scf.yield %32 : f16
          }
          %14 = affine.load %arg4[%arg8 * 8732 + %arg9 + %arg7 * 64] : memref<?xf16>
          %15 = arith.mulf %13, %14 : f16
          %16 = arith.index_cast %10 : i32 to index
          %17 = memref.load %arg0[%16] : memref<?xf16>
          %18 = arith.mulf %15, %17 : f16
          %19 = arith.extf %18 : f16 to f32
          %20 = arith.extf %15 : f16 to f32
          affine.for %arg10 = 0 to 81 {
            %21 = arith.index_cast %arg10 : index to i32
            %22 = affine.load %arg0[%arg9 + %arg10 * 8732 + %arg8 * 707292 + %arg7 * 64] : memref<?xf16>
            %23 = arith.extf %22 : f16 to f32
            %24 = func.call @__nv_fast_expf(%23) : (f32) -> f32
            %25 = arith.truncf %24 : f32 to f16
            %26 = arith.extf %25 : f16 to f32
            %27 = arith.mulf %26, %19 : f32
            %28 = arith.cmpi eq, %21, %7 : i32
            %29 = scf.if %28 -> (f32) {
              %35 = arith.subf %20, %27 : f32
              scf.yield %35 : f32
            } else {
              %35 = arith.negf %27 : f32
              scf.yield %35 : f32
            }
            %30 = arith.truncf %29 : f32 to f16
            affine.store %30, %arg6[%arg9 + %arg10 * 8732 + %arg8 * 707292 + %arg7 * 64] : memref<?xf16>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_fast_expf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
