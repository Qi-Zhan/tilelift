// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s

// CHECK-LABEL: def unsigned_cmpi
// CHECK-NOT: <cmp>
// CHECK: if (
// CHECK-SAME: <

module {
  func.func @unsigned_cmpi(%out: memref<8xf32>) {
    affine.parallel (%block) = (0) to (1) {
      %out_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      func.call @unsigned_cmpi_block(%out_ptr) : (!tt.ptr<f32>) -> ()
    }
    return
  }

  func.func @unsigned_cmpi_block(%out: !tt.ptr<f32>) attributes {tile.extracted_block, tile.source_func = @unsigned_cmpi} {
    %idx = tt.make_range 0 to 8 : tensor<8xindex>
    %idx_i32 = arith.index_cast %idx : tensor<8xindex> to tensor<8xi32>
    %limit = arith.constant 4 : i32
    %limit_s = tt.splat %limit : i32 -> tensor<8xi32>
    %mask = arith.cmpi ult, %idx_i32, %limit_s : tensor<8xi32>
    %one = arith.constant 1.000000e+00 : f32
    %values = tt.splat %one : f32 -> tensor<8xf32>
    %ptr = tt.addptr %out, %idx : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
    tt.store %ptr, %values mask %mask : tensor<8xi1> : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
    return
  }
}
