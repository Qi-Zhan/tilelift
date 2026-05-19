// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK-LABEL: def scalar_load_no_fragment
// CHECK-NOT: T.alloc_fragment((), T.float32)
// CHECK: v{{[0-9]+}} = arg1[0]

module {
  func.func @scalar_load_no_fragment(%out: memref<1xf32>, %in: memref<1xf32>) {
    affine.parallel (%block) = (0) to (1) {
      %out_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %in_ptr = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      func.call @scalar_load_no_fragment_block(%out_ptr, %in_ptr) : (!tt.ptr<f32>, !tt.ptr<f32>) -> ()
    }
    return
  }

  func.func @scalar_load_no_fragment_block(%out: !tt.ptr<f32>, %in: !tt.ptr<f32>) attributes {tile.extracted_block, tile.source_func = @scalar_load_no_fragment} {
    %idx = tt.make_range 0 to 1 : tensor<1xindex>
    %v = tt.load %in : !tt.ptr<f32> -> f32
    tt.store %out, %v : !tt.ptr<f32>, f32
    return
  }
}
