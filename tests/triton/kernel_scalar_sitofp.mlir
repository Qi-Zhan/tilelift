// RUN: %tilelift-opt %s --tile-print-triton -o - | %FileCheck %s

// CHECK-LABEL: def kernel_scalar_sitofp_kernel(
// CHECK: {{v[0-9]+}} = arg0.to(tl.float32)

module {
  func.func @kernel_scalar_sitofp(%n: i32) {
    affine.parallel (%block) = (0) to (1) {
      func.call @kernel_scalar_sitofp_block(%n) : (i32) -> ()
    }
    return
  }

  func.func @kernel_scalar_sitofp_block(%n: i32) attributes {tile.extracted_block, tile.source_func = @kernel_scalar_sitofp} {
    %as_float = arith.sitofp %n : i32 to f32
    return
  }
}
