// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not="func.call @__nv_fmaf"

// CHECK-LABEL: func.func @fmaf_call_block
// CHECK: math.fma {{.*}} : tensor<4xf32>
// CHECK: math.fma {{.*}} : tensor<4xf32>
// CHECK: tt.store

module {
  func.func @fmaf_call_block(%a: memref<4xf32>, %b: memref<4xf32>, %c: memref<4xf32>, %out: memref<4xf32>) {
    affine.parallel (%tid) = (0) to (4) {
      %av = affine.load %a[%tid] : memref<4xf32>
      %bv = affine.load %b[%tid] : memref<4xf32>
      %cv = affine.load %c[%tid] : memref<4xf32>
      %r0 = func.call @__nv_fmaf(%av, %bv, %cv) : (f32, f32, f32) -> f32
      %r = func.call @__nv_fmaf_rn(%av, %bv, %r0) : (f32, f32, f32) -> f32
      memref.store %r, %out[%tid] : memref<4xf32>
    }
    return
  }
  func.func private @__nv_fmaf(f32, f32, f32) -> f32
  func.func private @__nv_fmaf_rn(f32, f32, f32) -> f32
}
