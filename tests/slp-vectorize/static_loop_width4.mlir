// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-slp-vectorize)' | %FileCheck %s --implicit-check-not=affine.for

// CHECK-LABEL: func.func @static_loop_width4
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<8x4xi1> : tensor<8x4x!tt.ptr<f16>> -> tensor<8x4xf16>
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<8x4xi1> : tensor<8x4x!tt.ptr<f16>> -> tensor<8x4xf16>
// CHECK: arith.addf {{.*}} : tensor<8x4xf16>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<8x4xi1> : tensor<8x4x!tt.ptr<f16>>, tensor<8x4xf16>
func.func @static_loop_width4(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %c: !tt.ptr<f16>) {
  %idx = tt.make_range 0 to 8 : tensor<8xindex>
  %limit = arith.constant 30 : index
  affine.for %lane = 0 to 4 {
    %lane_s = tt.splat %lane : index -> tensor<8xindex>
    %c4 = arith.constant 4 : index
    %c4_s = tt.splat %c4 : index -> tensor<8xindex>
    %base = arith.muli %idx, %c4_s : tensor<8xindex>
    %off = arith.addi %base, %lane_s : tensor<8xindex>
    %limit_s = tt.splat %limit : index -> tensor<8xindex>
    %mask = arith.cmpi slt, %off, %limit_s : tensor<8xindex>
    %ap = tt.addptr %a, %off : !tt.ptr<f16>, tensor<8xindex> -> tensor<8x!tt.ptr<f16>>
    %av = tt.load %ap mask %mask : tensor<8xi1> : tensor<8x!tt.ptr<f16>> -> tensor<8xf16>
    %bp = tt.addptr %b, %off : !tt.ptr<f16>, tensor<8xindex> -> tensor<8x!tt.ptr<f16>>
    %bv = tt.load %bp mask %mask : tensor<8xi1> : tensor<8x!tt.ptr<f16>> -> tensor<8xf16>
    %sum = arith.addf %av, %bv : tensor<8xf16>
    %cp = tt.addptr %c, %off : !tt.ptr<f16>, tensor<8xindex> -> tensor<8x!tt.ptr<f16>>
    tt.store %cp, %sum mask %mask : tensor<8xi1> : tensor<8x!tt.ptr<f16>>, tensor<8xf16>
  }
  return
}
