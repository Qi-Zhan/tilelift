// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-simplify-index-arith)' | %FileCheck %s

// CHECK-LABEL: func.func @unknown_polygeist_floor_div_guard
// CHECK: arith.select
// CHECK: arith.select
func.func @unknown_polygeist_floor_div_guard(%idx: tensor<8xindex>) -> tensor<8xindex> {
  %c-1 = arith.constant -1 : index
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %neg_one = tt.splat %c-1 : index -> tensor<8xindex>
  %neg_idx = arith.subi %neg_one, %idx : tensor<8xindex>
  %zero = tt.splat %c0 : index -> tensor<8xindex>
  %is_negative = arith.cmpi slt, %idx, %zero : tensor<8xindex>
  %abs_floor_arg = arith.select %is_negative, %neg_idx, %idx : tensor<8xi1>, tensor<8xindex>
  %divisor = tt.splat %c4 : index -> tensor<8xindex>
  %trunc_quotient = arith.divsi %abs_floor_arg, %divisor : tensor<8xindex>
  %neg_quotient = arith.subi %neg_one, %trunc_quotient : tensor<8xindex>
  %floor_quotient = arith.select %is_negative, %neg_quotient, %trunc_quotient : tensor<8xi1>, tensor<8xindex>
  return %floor_quotient : tensor<8xindex>
}
