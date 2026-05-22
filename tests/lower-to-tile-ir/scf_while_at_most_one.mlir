// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=scf.while

// CHECK-LABEL: func.func @scf_while_at_most_one
// CHECK: tt.make_range 0 to 4 : tensor<4xindex>
// CHECK: tt.load
// CHECK: arith.select
// CHECK: tt.store

module {
  func.func @scf_while_at_most_one(%in: memref<?xf32>, %out: memref<?xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    affine.parallel (%tid) = (0) to (4) {
      %result:2 = scf.while (%i = %c0_i32, %acc = %cst) : (i32, f32) -> (f32, i32) {
        %active = arith.cmpi slt, %i, %c1_i32 : i32
        scf.condition(%active) %acc, %i : f32, i32
      } do {
      ^bb0(%arg0: f32, %arg1: i32):
        %value = memref.load %in[%tid] : memref<?xf32>
        %next = arith.addf %arg0, %value : f32
        %inc = arith.addi %arg1, %c1_i32 : i32
        scf.yield %inc, %next : i32, f32
      }
      memref.store %result#0, %out[%tid] : memref<?xf32>
    }
    return
  }
}
