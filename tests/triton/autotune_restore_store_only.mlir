// RUN: %tilelift-opt %S/../../bench/vadd/base_direct_half_frontend.lift.mlir --tile-print-triton -o - | %FileCheck %s

// CHECK: @triton.autotune(
// CHECK: restore_value=["arg2"]
// CHECK: @triton.jit

