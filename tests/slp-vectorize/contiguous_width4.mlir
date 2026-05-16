// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-slp-vectorize)' | %FileCheck %s --implicit-check-not="tensor<8x!tt.ptr<f32>> -> tensor<8xf32>"

// CHECK-LABEL: func.func @contiguous_width4
// CHECK: tt.load {{.*}} : tensor<8x4x!tt.ptr<f32>> -> tensor<8x4xf32>
// CHECK: math.exp {{.*}} : tensor<8x4xf32>
// CHECK: arith.divf {{.*}} : tensor<8x4xf32>
// CHECK: tt.store {{.*}} : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xf32>
func.func @contiguous_width4(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %one = arith.constant 1.000000e+00 : f32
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
  %n0 = arith.negf %x0 : tensor<8xf32>
  %e0 = math.exp %n0 : tensor<8xf32>
  %one0 = tt.splat %one : f32 -> tensor<8xf32>
  %d0 = arith.addf %e0, %one0 : tensor<8xf32>
  %y0 = arith.divf %x0, %d0 : tensor<8xf32>
  %n1 = arith.negf %x1 : tensor<8xf32>
  %e1 = math.exp %n1 : tensor<8xf32>
  %d1 = arith.addf %e1, %one0 : tensor<8xf32>
  %y1 = arith.divf %x1, %d1 : tensor<8xf32>
  %n2 = arith.negf %x2 : tensor<8xf32>
  %e2 = math.exp %n2 : tensor<8xf32>
  %d2 = arith.addf %e2, %one0 : tensor<8xf32>
  %y2 = arith.divf %x2, %d2 : tensor<8xf32>
  %n3 = arith.negf %x3 : tensor<8xf32>
  %e3 = math.exp %n3 : tensor<8xf32>
  %d3 = arith.addf %e3, %one0 : tensor<8xf32>
  %y3 = arith.divf %x3, %d3 : tensor<8xf32>
  %q0 = tt.addptr %out, %base : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %q0, %y0 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  %q1 = tt.addptr %out, %off1 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %q1, %y1 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  %q2 = tt.addptr %out, %off2 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %q2, %y2 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  %q3 = tt.addptr %out, %off3 : !tt.ptr<f32>, tensor<8xindex> -> tensor<8x!tt.ptr<f32>>
  tt.store %q3, %y3 : tensor<8x!tt.ptr<f32>>, tensor<8xf32>
  return
}
