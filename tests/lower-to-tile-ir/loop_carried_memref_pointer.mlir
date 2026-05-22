// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=memref.store --implicit-check-not=polygeist.subindex

// CHECK-LABEL: func.func @loop_carried_memref_pointer
// CHECK: scf.for
// CHECK: tt.addptr
// CHECK: tt.store
// CHECK: scf.yield

module {
  func.func @loop_carried_memref_pointer(%out: memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %one = arith.constant 1.000000e+00 : f32
    affine.parallel (%tid) = (0) to (8) {
      %base = "polygeist.subindex"(%out, %tid) : (memref<?xf32>, index) -> memref<?xf32>
      %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%ptr = %base) -> (memref<?xf32>) {
        memref.store %one, %ptr[%c0] : memref<?xf32>
        %next = "polygeist.subindex"(%ptr, %c1) : (memref<?xf32>, index) -> memref<?xf32>
        scf.yield %next : memref<?xf32>
      }
    }
    return
  }
}
