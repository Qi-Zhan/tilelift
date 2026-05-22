// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel --implicit-check-not=memref.store

// CHECK-LABEL: func.func @dynamic_grid_stride_once
// CHECK: tt.make_range 0 to 512 : tensor<512xindex>
// CHECK: arith.constant 1 : index
// CHECK: scf.for {{.*}} = {{.*}} to {{.*}} step {{.*}}
// CHECK: arith.cmpi slt, {{.*}} : tensor<512xindex>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<512xi1>

module {
  func.func @dynamic_grid_stride_once(%out: memref<?xf32>, %n: i32) {
    %cst = arith.constant 1.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c512 = arith.constant 512 : index
    %c1 = arith.constant 1 : index
    %c511_i32 = arith.constant 511 : i32
    %c512_i32 = arith.constant 512 : i32
    %sum = arith.addi %n, %c511_i32 : i32
    %blocks = arith.divsi %sum, %c512_i32 : i32
    %grid_i32 = arith.muli %blocks, %c512_i32 : i32
    %grid = arith.index_cast %grid_i32 : i32 to index
    %n_index = arith.index_cast %n : i32 to index
    affine.parallel (%tid) = (0) to (512) {
      scf.for %i = %tid to %n_index step %grid {
        memref.store %cst, %out[%i] : memref<?xf32>
      }
    }
    return
  }
}
