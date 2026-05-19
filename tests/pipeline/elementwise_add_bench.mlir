// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-pipeline)' | %FileCheck %s --implicit-check-not=affine.load --implicit-check-not=affine.store

// CHECK-LABEL: func.func @launch_elementwise_add_f32_block({{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>, {{%[^:]+}}: !tt.ptr<f32>
// CHECK-SAME: attributes
// CHECK-SAME: tile.extracted_block
// CHECK-NOT: tt.make_ptr
// CHECK: tt.get_program_id x
// CHECK: tt.make_range 0 to 256 : tensor<256xindex>
// CHECK: arith.cmpi slt
// CHECK: tt.addptr
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<256xi1>
// CHECK: tt.addptr
// CHECK: tt.load {{.*}} mask {{.*}} : tensor<256xi1>
// CHECK: arith.addf {{.*}} : tensor<256xf32>
// CHECK: tt.addptr
// CHECK: tt.store {{.*}} mask {{.*}} : tensor<256xi1>

#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>

module {
  func.func @launch_elementwise_add_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.addi %arg3, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%block) = (0) to (symbol(%3)) {
      "polygeist.noop"(%block, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%thread) = (0) to (256) {
        "polygeist.noop"(%thread, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%thread, %block)[%0] {
          %4 = affine.load %arg0[%thread + %block * 256] : memref<?xf32>
          %5 = affine.load %arg1[%thread + %block * 256] : memref<?xf32>
          %6 = arith.addf %4, %5 : f32
          affine.store %6, %arg2[%thread + %block * 256] : memref<?xf32>
        }
      }
    }
    return
  }
}
