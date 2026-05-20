// RUN: %tilelift-opt %S/../../bench/adam/adam_f32.lift.mlir --tile-print-triton -o - | %FileCheck %s

// CHECK: @triton.autotune(
// CHECK: restore_value=["arg0", "arg1", "arg2"]
// CHECK: @triton.jit

