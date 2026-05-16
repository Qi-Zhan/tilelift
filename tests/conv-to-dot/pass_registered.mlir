// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-conv-to-dot)' | %FileCheck %s

// CHECK-LABEL: func.func @pass_registered
func.func @pass_registered() {
  return
}
