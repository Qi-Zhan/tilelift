// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-schedule-reductions)' | %FileCheck %s --implicit-check-not="tensor<256x4096xi32>"

// CHECK-LABEL: func.func @launch_soa
// CHECK: %[[C64:.*]] = arith.constant 64 : i32
// CHECK: arith.divsi %arg2, %[[C64]] : i32

// CHECK-LABEL: func.func @launch_soa_block
// CHECK: tt.make_range 0 to 64 : tensor<64xindex>
// CHECK: affine.for {{.*}} = 0 to 4096 step 256
// CHECK: tt.make_range 0 to 256 : tensor<256xindex>
// CHECK: tt.load {{.*}} : tensor<256x64x!tt.ptr<i32>> -> tensor<256x64xi32>
// CHECK: tt.reduce {{.*}} axis = 0
// CHECK: tt.store {{.*}} : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
module {
  func.func @launch_soa(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: i32, %arg3: i32, %arg4: i32) {
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.divsi %arg2, %c256_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <i32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <i32>
      func.call @launch_soa_block(%2, %3, %arg2, %arg3, %arg4) : (!tt.ptr<i32>, !tt.ptr<i32>, i32, i32, i32) -> ()
    }
    return
  }

  func.func @launch_soa_block(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {tile.extracted_block, tile.source_func = @launch_soa} {
    %c4096 = arith.constant 4096 : index
    %c256 = arith.constant 256 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_range 0 to 256 : tensor<256xindex>
    %3 = tt.expand_dims %2, 1 : tensor<256xindex> -> tensor<256x1xindex>
    %4 = tt.broadcast %3 : tensor<256x1xindex> -> tensor<256x4096xindex>
    %5 = tt.make_range 0 to 4096 : tensor<4096xindex>
    %6 = tt.expand_dims %5, 0 : tensor<4096xindex> -> tensor<1x4096xindex>
    %7 = tt.broadcast %6 : tensor<1x4096xindex> -> tensor<256x4096xindex>
    %8 = tt.splat %c4096 : index -> tensor<256x4096xindex>
    %9 = arith.muli %7, %8 : tensor<256x4096xindex>
    %10 = arith.addi %4, %9 : tensor<256x4096xindex>
    %11 = tt.splat %1 : index -> tensor<256x4096xindex>
    %12 = tt.splat %c256 : index -> tensor<256x4096xindex>
    %13 = arith.muli %11, %12 : tensor<256x4096xindex>
    %14 = arith.addi %10, %13 : tensor<256x4096xindex>
    %15 = tt.addptr %arg0, %14 : !tt.ptr<i32>, tensor<256x4096xindex> -> tensor<256x4096x!tt.ptr<i32>>
    %16 = tt.load %15 : tensor<256x4096x!tt.ptr<i32>> -> tensor<256x4096xi32>
    %17 = tt.reduce %16 axis = 1 {
    ^bb0(%lhs: i32, %rhs: i32):
      %22 = arith.addi %lhs, %rhs : i32
      tt.reduce.return %22 : i32
    } : (tensor<256x4096xi32>) -> tensor<256xi32>
    %18 = arith.muli %1, %c256 : index
    %19 = tt.splat %18 : index -> tensor<256xindex>
    %20 = arith.addi %2, %19 : tensor<256xindex>
    %21 = tt.addptr %arg1, %20 : !tt.ptr<i32>, tensor<256xindex> -> tensor<256x!tt.ptr<i32>>
    tt.store %21, %17 : tensor<256x!tt.ptr<i32>>, tensor<256xi32>
    return
  }
}
