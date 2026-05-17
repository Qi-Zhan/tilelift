// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-assign-layout)' | %FileCheck %s --implicit-check-not=tt.reshape --implicit-check-not="tt.load {{.*}} : tensor<8x4x!tt.ptr<f16>> -> tensor<8x4xf16>"

// CHECK-LABEL: func.func @contiguous_store_flatten
// CHECK: tt.make_range 0 to 32 : tensor<32xindex>
// CHECK: arith.cmpi {{.*}} : tensor<32xindex>
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<32xi1> : tensor<32x!tt.ptr<f16>> -> tensor<32xf16>
// CHECK: arith.addf {{.*}} : tensor<32xf16>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<32xi1> : tensor<32x!tt.ptr<f16>>, tensor<32xf16>
#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 4 + s0 - 1 >= 0)>

func.func @contiguous_store_flatten(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %c: !tt.ptr<f16>) {
  %rows = tt.make_range 0 to 8 : tensor<8xindex>
  %lanes = tt.make_range 0 to 4 : tensor<4xindex>
  %lanes_e = tt.expand_dims %lanes, 0 : tensor<4xindex> -> tensor<1x4xindex>
  %lanes_b = tt.broadcast %lanes_e : tensor<1x4xindex> -> tensor<8x4xindex>
  %rows_e = tt.expand_dims %rows, 1 : tensor<8xindex> -> tensor<8x1xindex>
  %rows_b = tt.broadcast %rows_e : tensor<8x1xindex> -> tensor<8x4xindex>
  %c4 = arith.constant 4 : index
  %c4s = tt.splat %c4 : index -> tensor<8x4xindex>
  %row_base = arith.muli %rows_b, %c4s : tensor<8x4xindex>
  %off = arith.addi %row_base, %lanes_b : tensor<8x4xindex>
  %limit = arith.constant 32 : index
  %limits = tt.splat %limit : index -> tensor<8x4xindex>
  %mask = tt.mask "(d0, d1)[s0] : (-d0 - d1 * 4 + s0 - 1 >= 0)"(%lanes_b, %rows_b, %limits) : (tensor<8x4xindex>, tensor<8x4xindex>, tensor<8x4xindex>) -> tensor<8x4xi1>
  %ap = tt.addptr %a, %off : !tt.ptr<f16>, tensor<8x4xindex> -> tensor<8x4x!tt.ptr<f16>>
  %av = tt.load %ap mask %mask : tensor<8x4xi1> : tensor<8x4x!tt.ptr<f16>> -> tensor<8x4xf16>
  %bp = tt.addptr %b, %off : !tt.ptr<f16>, tensor<8x4xindex> -> tensor<8x4x!tt.ptr<f16>>
  %bv = tt.load %bp mask %mask : tensor<8x4xi1> : tensor<8x4x!tt.ptr<f16>> -> tensor<8x4xf16>
  %sum = arith.addf %av, %bv : tensor<8x4xf16>
  %cp = tt.addptr %c, %off : !tt.ptr<f16>, tensor<8x4xindex> -> tensor<8x4x!tt.ptr<f16>>
  tt.store %cp, %sum mask %mask : tensor<8x4xi1> : tensor<8x4x!tt.ptr<f16>>, tensor<8x4xf16>
  return
}
