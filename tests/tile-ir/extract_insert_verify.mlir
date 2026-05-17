// RUN: ! %tilelift-opt %s -o /dev/null 2>&1 | %FileCheck %s

func.func @bad_extract(%src: tensor<16x16x8x8xf32>, %i: index, %j: index)
    -> tensor<16x8xf32> {
  // CHECK: result shape must match source prefix shape
  %slice = tt.extract %src[%i, %j] : tensor<16x16x8x8xf32> -> tensor<16x8xf32>
  return %slice : tensor<16x8xf32>
}
