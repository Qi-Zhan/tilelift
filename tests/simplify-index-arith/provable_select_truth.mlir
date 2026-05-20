// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-simplify-index-arith)' | %FileCheck %s

// CHECK-LABEL: func.func @nonnegative_remainder_select_false
// CHECK: %[[REM:.*]] = arith.remsi
// CHECK-NOT: arith.select
// CHECK: return %[[REM]]
func.func @nonnegative_remainder_select_false() -> tensor<8xindex> {
  %c0 = arith.constant 0 : index
  %c8_i32 = arith.constant 8 : i32
  %c4 = arith.constant 4 : index
  %pid_i32 = tt.get_program_id x : i32
  %base_i32 = arith.muli %pid_i32, %c8_i32 : i32
  %range = tt.make_range 0 to 8 : tensor<8xindex>
  %base = arith.index_cast %base_i32 : i32 to index
  %base_splat = tt.splat %base : index -> tensor<8xindex>
  %idx = arith.addi %base_splat, %range : tensor<8xindex>
  %divisor = tt.splat %c4 : index -> tensor<8xindex>
  %rem = arith.remsi %idx, %divisor : tensor<8xindex>
  %zero = tt.splat %c0 : index -> tensor<8xindex>
  %is_negative = arith.cmpi slt, %rem, %zero : tensor<8xindex>
  %adjusted = arith.addi %rem, %divisor : tensor<8xindex>
  %result = arith.select %is_negative, %adjusted, %rem : tensor<8xi1>, tensor<8xindex>
  return %result : tensor<8xindex>
}

// CHECK-LABEL: func.func @nonnegative_select_true
// CHECK: %[[IDX:.*]] = arith.addi
// CHECK: %[[TRUE:.*]] = arith.addi %[[IDX]],
// CHECK-NOT: arith.select
// CHECK: return %[[TRUE]]
func.func @nonnegative_select_true() -> tensor<8xindex> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8_i32 = arith.constant 8 : i32
  %pid_i32 = tt.get_program_id x : i32
  %base_i32 = arith.muli %pid_i32, %c8_i32 : i32
  %range = tt.make_range 0 to 8 : tensor<8xindex>
  %base = arith.index_cast %base_i32 : i32 to index
  %base_splat = tt.splat %base : index -> tensor<8xindex>
  %idx = arith.addi %base_splat, %range : tensor<8xindex>
  %zero = tt.splat %c0 : index -> tensor<8xindex>
  %one = tt.splat %c1 : index -> tensor<8xindex>
  %two = tt.splat %c2 : index -> tensor<8xindex>
  %cond = arith.cmpi sge, %idx, %zero : tensor<8xindex>
  %true_value = arith.addi %idx, %one : tensor<8xindex>
  %false_value = arith.addi %idx, %two : tensor<8xindex>
  %result = arith.select %cond, %true_value, %false_value : tensor<8xi1>, tensor<8xindex>
  return %result : tensor<8xindex>
}

