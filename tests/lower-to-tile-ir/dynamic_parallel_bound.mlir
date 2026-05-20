// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel

// CHECK-LABEL: func.func @dynamic_parallel_bound
// CHECK: %[[UB:.*]] = arith.index_cast
// CHECK: %[[RANGE:.*]] = tt.make_range 0 to 4 : tensor<4xindex>
// CHECK: %[[UB_SPLAT:.*]] = tt.splat %[[UB]] : index -> tensor<4xindex>
// CHECK: %[[MASK:.*]] = arith.cmpi slt, %[[RANGE]], %[[UB_SPLAT]] : tensor<4xindex>
// CHECK: tt.store {{.*}} mask %[[MASK]]

module {
  func.func @dynamic_parallel_bound(%out: memref<?xf32>, %n: i32) {
    %c4_i32 = arith.constant 4 : i32
    %one = arith.constant 1.000000e+00 : f32
    %is_small = arith.cmpi slt, %n, %c4_i32 : i32
    %bound_i32 = arith.select %is_small, %n, %c4_i32 : i32
    %bound = arith.index_cast %bound_i32 : i32 to index
    affine.parallel (%tid) = (0) to (symbol(%bound)) {
      affine.store %one, %out[%tid] : memref<?xf32>
    }
    return
  }
}
