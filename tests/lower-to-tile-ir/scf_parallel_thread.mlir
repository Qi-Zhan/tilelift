// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=scf.parallel --implicit-check-not=memref.load --implicit-check-not=memref.store

// CHECK-LABEL: func.func @scf_parallel_thread
// CHECK: tt.make_range 0 to 128 : tensor<128xindex>
// CHECK: tt.load
// CHECK: arith.addf {{.*}} : tensor<128xf32>
// CHECK: tt.store

module {
  func.func @scf_parallel_thread(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    scf.parallel (%tid) = (%c0) to (%c128) step (%c1) {
      %a = memref.load %arg0[%tid] : memref<?xf32>
      %b = memref.load %arg1[%tid] : memref<?xf32>
      %sum = arith.addf %a, %b : f32
      memref.store %sum, %arg2[%tid] : memref<?xf32>
    }
    return
  }
}
