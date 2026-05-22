// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel --implicit-check-not=memref.load --implicit-check-not=memref.store

// CHECK-LABEL: func.func @dynamic_thread_lower_scf_for
// CHECK: %[[LANE:.*]] = arith.remsi
// CHECK: %[[TRIP:.*]] = arith.divsi
// CHECK: scf.for {{.*}} to %[[TRIP]]
// CHECK: %[[ACTIVE:.*]] = arith.cmpi slt
// CHECK: arith.select %[[ACTIVE]]
// CHECK: tt.store

module {
  func.func @dynamic_thread_lower_scf_for(%in: memref<?xf32>, %out: memref<?xf32>, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    affine.parallel (%tid) = (0) to (32) {
      %lane = arith.remsi %tid, %c32 : index
      %acc = scf.for %i = %lane to %n step %c32 iter_args(%sum = %c0) -> (index) {
        %next = arith.addi %sum, %i : index
        scf.yield %next : index
      }
      %as_i32 = arith.index_cast %acc : index to i32
      %as_f32 = arith.sitofp %as_i32 : i32 to f32
      memref.store %as_f32, %out[%tid] : memref<?xf32>
    }
    return
  }
}
