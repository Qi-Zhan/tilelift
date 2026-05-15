// RUN: ! %tilelift-opt %s --tile-print-tilelang -o - 2>&1 | %FileCheck %s

// CHECK: error: cannot print unsupported operation to TileLang
// CHECK-NOT: unsupported op

module {
  func.func @unsupported_op_fails() {
    affine.parallel (%block) = (0) to (1) {
      func.call @unsupported_op_fails_block() : () -> ()
    }
    return
  }

  func.func @unsupported_op_fails_block() attributes {tile.extracted_block, tile.source_func = @unsupported_op_fails} {
    %scratch = memref.alloca() : memref<f32>
    return
  }
}
