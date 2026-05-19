// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.if --implicit-check-not=affine.store

#set = affine_set<(d0) : (127 - d0 >= 0)>

// CHECK-LABEL: func.func @masked_store_block
// CHECK: tt.make_range 0 to 256 : tensor<256xindex>
// CHECK: arith.cmpi sle
// CHECK: tt.addptr
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

module {
  func.func @masked_store_block(%out: memref<256xf32>) {
    %cst = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (256) {
      affine.if #set(%tid) {
        affine.store %cst, %out[%tid] : memref<256xf32>
      }
    }
    return
  }
}
