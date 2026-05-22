// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not="func.call @__nv_floorf"

// CHECK-LABEL: func.func @nv_floorf_call
// CHECK: math.floor {{.*}} : tensor<8xf32>
// CHECK: arith.fptosi {{.*}} : tensor<8xf32> to tensor<8xi32>

module {
  func.func @nv_floorf_call(%arg0: memref<8xf32>, %arg1: memref<8xi32>) {
    affine.parallel (%tid) = (0) to (8) {
      %x = affine.load %arg0[%tid] : memref<8xf32>
      %floor = func.call @__nv_floorf(%x) : (f32) -> f32
      %i = arith.fptosi %floor : f32 to i32
      affine.store %i, %arg1[%tid] : memref<8xi32>
    }
    return
  }
  func.func private @__nv_floorf(f32) -> f32
}
