// RUN: %tilelift-opt %s -o - | %FileCheck %s

// CHECK-LABEL: func.func @extract_insert
// CHECK: tt.extract {{.*}}[{{.*}}, {{.*}}] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
// CHECK: tt.insert {{.*}} into {{.*}}[{{.*}}, {{.*}}] : tensor<16x16xf32>, tensor<16x16x8x8xf32> -> tensor<16x16x8x8xf32>

func.func @extract_insert(%src: tensor<16x16x8x8xf32>,
                          %value: tensor<16x16xf32>,
                          %i: index, %j: index)
    -> tensor<16x16x8x8xf32> {
  %slice = tt.extract %src[%i, %j] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
  %result = tt.insert %value into %src[%i, %j] : tensor<16x16xf32>, tensor<16x16x8x8xf32> -> tensor<16x16x8x8xf32>
  return %result : tensor<16x16x8x8xf32>
}
