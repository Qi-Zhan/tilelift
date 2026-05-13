// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel --implicit-check-not=affine.load --implicit-check-not=affine.store

// CHECK-LABEL: func.func @elementwise_add_block({{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>
// CHECK-NOT: tt.make_ptr
// CHECK: tt.make_range 0 to 256 : tensor<256xindex>
// CHECK: tt.addptr
// CHECK: tt.load
// CHECK: tt.addptr
// CHECK: tt.load
// CHECK: arith.addf {{.*}} : tensor<256xf32>
// CHECK: tt.addptr
// CHECK: tt.store

module {
  func.func @elementwise_add_block(%arg0: memref<?x256xf32>, %arg1: memref<?x256xf32>, %arg2: memref<?x256xf32>, %block: index) {
    affine.parallel (%tid) = (0) to (256) {
      %a = affine.load %arg0[%block, %tid] : memref<?x256xf32>
      %b = affine.load %arg1[%block, %tid] : memref<?x256xf32>
      %sum = arith.addf %a, %b : f32
      affine.store %sum, %arg2[%block, %tid] : memref<?x256xf32>
    }
    return
  }
}
