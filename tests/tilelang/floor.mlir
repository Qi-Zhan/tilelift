// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK-LABEL: def floor_f32
// CHECK: T.floor(

module {
  func.func @floor_f32(%out: memref<8xf32>) {
    affine.parallel (%block) = (0) to (1) {
      %out_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      func.call @floor_f32_block(%out_ptr) : (!tt.ptr<f32>) -> ()
    }
    return
  }

  func.func @floor_f32_block(%out: !tt.ptr<f32>) attributes {tile.extracted_block, tile.source_func = @floor_f32} {
    %idx = tt.make_range 0 to 8 : tensor<8xindex>
    %cst = arith.constant 1.500000e+00 : f32
    %value = tt.splat %cst : f32 -> tensor<8xf32>
    %floor = math.floor %value : tensor<8xf32>
    %ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %ptr, %floor : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    return
  }
}
