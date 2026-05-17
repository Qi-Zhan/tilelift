// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK-LABEL: def constant_splat_inline
// CHECK-NOT: {{\] = v[0-9]+$}}
// CHECK: T.if_then_else({{.*}}1.0{{.*}}0.0{{.*}}1.0{{.*}}0.0

module {
  func.func @constant_splat_inline() {
    affine.parallel (%block) = (0) to (1) {
      func.call @constant_splat_inline_block() : () -> ()
    }
    return
  }

  func.func @constant_splat_inline_block() attributes {tile.extracted_block, tile.source_func = @constant_splat_inline} {
    %zero = arith.constant 0.000000e+00 : f32
    %one = arith.constant 1.000000e+00 : f32
    %src = tt.splat %one : f32 -> tensor<8xf32>
    %zeros = tt.splat %zero : f32 -> tensor<8xf32>
    %cmp = arith.cmpf ogt, %src, %zeros : tensor<8xf32>
    %sel = arith.select %cmp, %src, %zeros : tensor<8xi1>, tensor<8xf32>
    return
  }
}
