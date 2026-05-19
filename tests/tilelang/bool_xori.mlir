// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK-LABEL: def bool_xori
// CHECK: (True) != (True)
// CHECK-NOT: ^ (-1)

module {
  func.func @bool_xori(%out: memref<8xi1>) {
    affine.parallel (%block) = (0) to (1) {
      %out_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <i1>
      func.call @bool_xori_block(%out_ptr) : (!tt.ptr<i1>) -> ()
    }
    return
  }

  func.func @bool_xori_block(%out: !tt.ptr<i1>) attributes {tile.extracted_block, tile.source_func = @bool_xori} {
    %idx = tt.make_range 0 to 8 : tensor<8xindex>
    %true = arith.constant true
    %pred = tt.splat %true : i1 -> tensor<8xi1>
    %inverted = arith.xori %pred, %pred : tensor<8xi1>
    %ptr = tt.addptr %out, %idx : !tt.ptr<i1>, tensor<8xindex> -> tensor<8x!tt.ptr<i1>>
    tt.store %ptr, %inverted : tensor<8x!tt.ptr<i1>>, tensor<8xi1>
    return
  }
}
