// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-simplify-index-arith)' | %FileCheck %s

// CHECK-LABEL: func.func @nonnegative_polygeist_floor_div
// CHECK: %[[C4:.*]] = arith.constant 4 : index
// CHECK: %[[IDX:.*]] = arith.addi
// CHECK: %[[DIVISOR:.*]] = tt.splat %[[C4]] : index -> tensor<8xindex>
// CHECK: %[[DIV:.*]] = arith.divsi %[[IDX]], %[[DIVISOR]]
// CHECK: return %[[DIV]]
func.func @nonnegative_polygeist_floor_div() -> tensor<8xindex> {
  %c-1 = arith.constant -1 : index
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8_i32 = arith.constant 8 : i32
  %pid_i32 = tt.get_program_id x : i32
  %base_i32 = arith.muli %pid_i32, %c8_i32 : i32
  %range = tt.make_range 0 to 8 : tensor<8xindex>
  %base = arith.index_cast %base_i32 : i32 to index
  %base_splat = tt.splat %base : index -> tensor<8xindex>
  %idx = arith.addi %base_splat, %range : tensor<8xindex>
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
