// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK-LABEL: def signed_div_rem
// CHECK: T.truncdiv(
// CHECK: T.truncmod(
// CHECK-NOT: // (
// CHECK-NOT: % (

module {
  func.func @signed_div_rem(%in: memref<8xi64>, %out: memref<8xi64>) {
    affine.parallel (%block) = (0) to (1) {
      %in_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <i64>
      %out_ptr = tt.make_ptr {tile.source_arg = 1 : i32} : <i64>
      func.call @signed_div_rem_block(%in_ptr, %out_ptr) : (!tt.ptr<i64>, !tt.ptr<i64>) -> ()
    }
    return
  }

  func.func @signed_div_rem_block(%in: !tt.ptr<i64>, %out: !tt.ptr<i64>) attributes {tile.extracted_block, tile.source_func = @signed_div_rem} {
    %idx = tt.make_range 0 to 8 : tensor<8xindex>
    %in_ptr = tt.addptr %in, %idx : !tt.ptr<i64>, tensor<8xindex> -> tensor<8x!tt.ptr<i64>>
    %value = tt.load %in_ptr : tensor<8x!tt.ptr<i64>> -> tensor<8xi64>
    %c2048 = arith.constant 2048 : i64
    %divisor = tt.splat %c2048 : i64 -> tensor<8xi64>
    %quot = arith.divsi %value, %divisor : tensor<8xi64>
    %rem = arith.remsi %value, %divisor : tensor<8xi64>
    %sum = arith.addi %quot, %rem : tensor<8xi64>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<i64>, tensor<8xindex> -> tensor<8x!tt.ptr<i64>>
    tt.store %out_ptr, %sum : tensor<8x!tt.ptr<i64>>, tensor<8xi64>
    return
  }
}
