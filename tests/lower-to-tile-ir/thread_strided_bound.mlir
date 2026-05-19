// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel --implicit-check-not=affine.if --implicit-check-not=memref.store

// CHECK-LABEL: func.func @thread_strided_bound
// CHECK: tt.make_range 0 to 256 : tensor<256xindex>
// CHECK: arith.constant 4 : index
// CHECK: scf.for {{.*}} = {{.*}} to {{.*}} step {{.*}}
// CHECK: arith.cmpi slt, {{.*}} : tensor<256xindex>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

module {
  func.func @thread_strided_bound(%out: memref<1024xf32>) {
    %cst = arith.constant 1.000000e+00 : f32
    %c1024 = arith.constant 1024 : index
    %c256 = arith.constant 256 : index
    affine.parallel (%tid) = (0) to (256) {
      scf.for %i = %tid to %c1024 step %c256 {
        memref.store %cst, %out[%i] : memref<1024xf32>
      }
    }
    return
  }
}
