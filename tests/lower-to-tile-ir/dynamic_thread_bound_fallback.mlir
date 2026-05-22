// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel

// CHECK-LABEL: func.func @dynamic_thread_bound_fallback
// CHECK: %[[RANGE:.*]] = tt.make_range 0 to 1024 : tensor<1024xindex>
// CHECK: %[[N:.*]] = tt.splat %arg1 : index -> tensor<1024xindex>
// CHECK: %[[MASK:.*]] = arith.cmpi slt, %[[RANGE]], %[[N]] : tensor<1024xindex>
// CHECK: tt.store {{.*}} mask %[[MASK]]

module {
  func.func @dynamic_thread_bound_fallback(%out: memref<?xf32>, %n: index) {
    %one = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (symbol(%n)) {
      affine.store %one, %out[%tid] : memref<?xf32>
    }
    return
  }
}
