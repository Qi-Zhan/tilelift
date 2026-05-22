// RUN: %tilelift-opt %S/../../bench/vadd/base_f16_type_repaired.lift.mlir --tile-print-triton -o - | %FileCheck %s

// CHECK: @triton.autotune(
// CHECK: restore_value=["arg2"]
// CHECK: @triton.jit
