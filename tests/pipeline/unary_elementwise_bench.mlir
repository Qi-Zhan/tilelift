// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-pipeline)' | %FileCheck %s --implicit-check-not=affine.load --implicit-check-not=affine.store --implicit-check-not=scf.if

// CHECK-LABEL: func.func @launch_elu_f32_block({{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<256xi1>
// CHECK: math.exp {{.*}} : tensor<256xf32>
// CHECK: arith.select {{.*}} : tensor<256xi1>, tensor<256xf32>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

// CHECK-LABEL: func.func @launch_gelu_f32_block({{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<256xi1>
// CHECK: arith.maximumf {{.*}} : tensor<256xf32>
// CHECK: arith.minimumf {{.*}} : tensor<256xf32>
// CHECK: math.tanh {{.*}} : tensor<256xf32>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

// CHECK-LABEL: func.func @launch_hardshrink_f32_block({{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<256xi1>
// CHECK: arith.cmpf ogt
// CHECK: arith.cmpf olt
// CHECK: arith.select {{.*}} : tensor<256xi1>, tensor<256xi1>
// CHECK: arith.select {{.*}} : tensor<256xi1>, tensor<256xf32>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

// CHECK-LABEL: func.func @launch_hardswish_f32_block({{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<256xi1>
// CHECK: arith.cmpf oge
// CHECK: arith.cmpf ole
// CHECK: arith.divf {{.*}} : tensor<256xf32>
// CHECK: arith.select {{.*}} : tensor<256xi1>, tensor<256xf32>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

// CHECK-LABEL: func.func @launch_relu_f32_block({{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<256xi1>
// CHECK: arith.maximumf {{.*}} : tensor<256xf32>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

// CHECK-LABEL: func.func @launch_sigmoid_f32_block({{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<256xi1>
// CHECK: arith.maximumf {{.*}} : tensor<256xf32>
// CHECK: arith.minimumf {{.*}} : tensor<256xf32>
// CHECK: math.exp {{.*}} : tensor<256xf32>
// CHECK: arith.divf {{.*}} : tensor<256xf32>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>

module {
  func.func @launch_elu_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = arith.addi %arg2, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%3)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (256) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%thread, %block)[%0] {
          %4 = affine.load %arg0[%thread + %block * 256] : memref<?xf32>
          %5 = arith.cmpf ogt, %4, %cst : f32
          %6 = scf.if %5 -> (f32) {
            scf.yield %4 : f32
          } else {
            %7 = math.exp %4 : f32
            %8 = arith.subf %7, %cst_0 : f32
            scf.yield %8 : f32
          }
          affine.store %6, %arg1[%thread + %block * 256] : memref<?xf32>
        }
      }
    }
    return
  }

  func.func @launch_gelu_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 5.000000e-01 : f32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %cst_1 = arith.constant 4.471500e-02 : f32
    %cst_2 = arith.constant 0.79788456080286541 : f64
    %cst_3 = arith.constant 88.3762589 : f32
    %cst_4 = arith.constant -88.3762589 : f32
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = arith.addi %arg2, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%3)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (256) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%thread, %block)[%0] {
          %4 = affine.load %arg0[%thread + %block * 256] : memref<?xf32>
          %5 = func.call @__nv_fmaxf(%4, %cst_4) : (f32, f32) -> f32
          %6 = func.call @__nv_fminf(%5, %cst_3) : (f32, f32) -> f32
          %7 = arith.mulf %6, %cst : f32
          %8 = arith.mulf %6, %cst_1 : f32
          %9 = arith.mulf %8, %6 : f32
          %10 = arith.mulf %9, %6 : f32
          %11 = arith.addf %6, %10 : f32
          %12 = arith.extf %11 : f32 to f64
          %13 = arith.mulf %12, %cst_2 : f64
          %14 = arith.truncf %13 : f64 to f32
          %15 = func.call @__nv_tanhf(%14) : (f32) -> f32
          %16 = arith.addf %15, %cst_0 : f32
          %17 = arith.mulf %7, %16 : f32
          affine.store %17, %arg1[%thread + %block * 256] : memref<?xf32>
        }
      }
    }
    return
  }

  func.func @launch_hardshrink_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 5.000000e-01 : f32
    %cst_0 = arith.constant -5.000000e-01 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = arith.addi %arg2, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = llvm.mlir.undef : f32
    affine.parallel (%block) = (0) to (symbol(%3)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (256) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%thread, %block)[%0] {
          %5 = affine.load %arg0[%thread + %block * 256] : memref<?xf32>
          %6 = arith.cmpf ogt, %5, %cst : f32
          %7 = scf.if %6 -> (i1) {
            scf.yield %true : i1
          } else {
            %11 = arith.cmpf olt, %5, %cst_0 : f32
            scf.yield %11 : i1
          }
          %8 = arith.xori %7, %true : i1
          %9 = arith.select %7, %5, %4 : f32
          %10 = arith.select %8, %cst_1, %9 : f32
          affine.store %10, %arg1[%thread + %block * 256] : memref<?xf32>
        }
      }
    }
    return
  }

  func.func @launch_hardswish_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 3.000000e+00 : f32
    %cst_0 = arith.constant -3.000000e+00 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant 6.000000e+00 : f32
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = arith.addi %arg2, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%3)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (256) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%thread, %block)[%0] {
          %4 = affine.load %arg0[%thread + %block * 256] : memref<?xf32>
          %5 = arith.cmpf oge, %4, %cst : f32
          %6 = scf.if %5 -> (f32) {
            scf.yield %4 : f32
          } else {
            %7 = arith.cmpf ole, %4, %cst_0 : f32
            %8 = scf.if %7 -> (f32) {
              scf.yield %cst_1 : f32
            } else {
              %9 = arith.addf %4, %cst : f32
              %10 = arith.mulf %4, %9 : f32
              %11 = arith.divf %10, %cst_2 : f32
              scf.yield %11 : f32
            }
            scf.yield %8 : f32
          }
          affine.store %6, %arg1[%thread + %block * 256] : memref<?xf32>
        }
      }
    }
    return
  }

  func.func @launch_relu_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = arith.addi %arg2, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%3)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (256) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%thread, %block)[%0] {
          %4 = affine.load %arg0[%thread + %block * 256] : memref<?xf32>
          %5 = func.call @__nv_fmaxf(%cst, %4) : (f32, f32) -> f32
          affine.store %5, %arg1[%thread + %block * 256] : memref<?xf32>
        }
      }
    }
    return
  }

  func.func @launch_sigmoid_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 88.3762589 : f32
    %cst_1 = arith.constant -88.3762589 : f32
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = arith.addi %arg2, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%3)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (256) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%thread, %block)[%0] {
          %4 = affine.load %arg0[%thread + %block * 256] : memref<?xf32>
          %5 = func.call @__nv_fmaxf(%4, %cst_1) : (f32, f32) -> f32
          %6 = func.call @__nv_fminf(%5, %cst_0) : (f32, f32) -> f32
          %7 = arith.negf %6 : f32
          %8 = math.exp %7 : f32
          %9 = arith.addf %8, %cst : f32
          %10 = arith.divf %cst, %9 : f32
          affine.store %10, %arg1[%thread + %block * 256] : memref<?xf32>
        }
      }
    }
    return
  }

  func.func private @__nv_fminf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_fmaxf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_tanhf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
