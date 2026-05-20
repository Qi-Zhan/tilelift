// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-lower-to-tile-ir)' | %FileCheck %s --implicit-check-not=affine.parallel --implicit-check-not=memref.store

// CHECK-LABEL: func.func @semi_affine_floor_div_bound
// CHECK: affine.for {{.*}} = 0 to 1
// CHECK: arith.divsi {{.*}} : tensor<256xindex>
// CHECK: arith.cmpi slt, {{.*}} : tensor<256xindex>
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

#map = affine_map<(d0)[s0, s1, s2] -> ((-d0 + s0 * 256 + s1 - s2 * 256 - 1) floordiv (s0 * 256))>

module {
  func.func @semi_affine_floor_div_bound(%out: memref<?xf32>, %n_arg: i32) attributes {tile.extracted_block} {
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %cst = arith.constant 1.000000e+00 : f32
    %sum = arith.addi %n_arg, %c255_i32 : i32
    %grid_i32 = arith.divsi %sum, %c256_i32 : i32
    %grid = arith.index_cast %grid_i32 : i32 to index
    %n = arith.index_cast %n_arg : i32 to index
    %pid_i32 = tt.get_program_id x : i32
    %pid = arith.index_cast %pid_i32 : i32 to index
    affine.parallel (%tid) = (0) to (256) {
      affine.for %i = 0 to #map(%tid)[%grid, %n, %pid] {
        affine.store %cst, %out[%tid + %i * 256] : memref<?xf32>
      }
    }
    return
  }
}
