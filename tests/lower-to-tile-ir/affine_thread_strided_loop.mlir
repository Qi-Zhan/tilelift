// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.for

#lb = affine_map<(d0) -> (d0)>
#ub = affine_map<()[s0] -> (s0)>

// CHECK-LABEL: func.func @affine_thread_strided_loop
// CHECK: tt.make_range 0 to 256 : tensor<256xindex>
// CHECK: scf.for
// CHECK: arith.cmpi slt
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

module {
  func.func @affine_thread_strided_loop(%in: memref<?xf32>, %out: memref<?xf32>, %n: index) {
    affine.parallel (%tid) = (0) to (256) {
      affine.for %i = #lb(%tid) to #ub()[%n] step 256 {
        %v = affine.load %in[%i] : memref<?xf32>
        affine.store %v, %out[%i] : memref<?xf32>
      }
    }
    return
  }
}
