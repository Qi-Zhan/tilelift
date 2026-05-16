// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-slp-vectorize)' | %FileCheck %s

// CHECK-LABEL: func.func @external_use_negative
// CHECK: tt.store {{.*}} : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
// CHECK: tt.store {{.*}} : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
// CHECK: tt.store {{.*}} : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
// CHECK: tt.store {{.*}} : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
// CHECK-NOT: tensor<8x4xf32>
func.func @external_use_negative(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>, %side: !tt.ptr<f32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %idx = tt.make_range 0 to 8 : tensor<8xindex>
  %s4 = tt.splat %c4 : index -> tensor<8xindex>
  %base = arith.muli %idx, %s4 : tensor<8xindex>
  %s1 = tt.splat %c1 : index -> tensor<8xindex>
  %off1 = arith.addi %base, %s1 : tensor<8xindex>
  %s2 = tt.splat %c2 : index -> tensor<8xindex>
  %off2 = arith.addi %base, %s2 : tensor<8xindex>
  %s3 = tt.splat %c3 : index -> tensor<8xindex>
  %off3 = arith.addi %base, %s3 : tensor<8xindex>
  %p0 = tt.addptr %in, %base : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  %x0 = tt.load %p0 : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
  %p1 = tt.addptr %in, %off1 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  %x1 = tt.load %p1 : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
  %p2 = tt.addptr %in, %off2 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  %x2 = tt.load %p2 : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
  %p3 = tt.addptr %in, %off3 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  %x3 = tt.load %p3 : tensor<8x!tt.ptr<f32>> -> tensor<8xf32>
  %side_ptr = tt.addptr %side, %base : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %side_ptr, %x0 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  %q0 = tt.addptr %out, %base : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %q0, %x0 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  %q1 = tt.addptr %out, %off1 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %q1, %x1 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  %q2 = tt.addptr %out, %off2 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %q2, %x2 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  %q3 = tt.addptr %out, %off3 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %q3, %x3 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  return
}
