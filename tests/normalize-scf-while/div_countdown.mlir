// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-normalize-scf-while)' | %FileCheck %s --implicit-check-not=scf.while

// CHECK-LABEL: func.func @div_countdown
// CHECK: %[[TRIP:.*]] = arith.constant 8 : index
// CHECK: scf.for {{.*}} to %[[TRIP]]
// CHECK: arith.divsi
// CHECK: scf.yield

module {
  func.func @div_countdown(%out: memref<1xi32>) {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c128_i32 = arith.constant 128 : i32
    %result = scf.while (%stride = %c128_i32) : (i32) -> i32 {
      %keep_going = arith.cmpi sgt, %stride, %c0_i32 : i32
      scf.condition(%keep_going) %stride : i32
    } do {
    ^bb0(%stride: i32):
      %next = arith.divsi %stride, %c2_i32 : i32
      scf.yield %next : i32
    }
    memref.store %result, %out[%c0] : memref<1xi32>
    return
  }
}
