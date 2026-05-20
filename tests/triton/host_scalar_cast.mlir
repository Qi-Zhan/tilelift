// RUN: %tilelift-opt %s --tile-print-triton -o - | %FileCheck %s --implicit-check-not=".to(tl.int64)"

// CHECK: @triton.autotune(
// CHECK: triton.Config({}, num_warps=4, num_stages=3)
// CHECK: triton.Config({}, num_warps=8, num_stages=4)
// CHECK: key=[]
// CHECK: @triton.jit
// CHECK: {{v[0-9]+}} = arg0

module {
  func.func @host_scalar_cast(%k: i32) {
    affine.parallel (%block) = (0) to (1) {
      func.call @host_scalar_cast_block(%k) : (i32) -> ()
    }
    return
  }

  func.func @host_scalar_cast_block(%k: i32) attributes {tile.extracted_block, tile.source_func = @host_scalar_cast} {
    %wide = arith.extsi %k : i32 to i64
    return
  }
}
