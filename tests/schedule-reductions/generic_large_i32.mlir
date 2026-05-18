// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-schedule-reductions)' | %FileCheck %s --implicit-check-not="tensor<128x8192xi32>"

// CHECK-LABEL: func.func @launch_generic
// CHECK: arith.constant 64 : i32
// CHECK-LABEL: func.func @launch_generic_block
// CHECK: tt.make_range 0 to 64 : tensor<64xindex>
// CHECK: affine.for {{.*}} = 0 to 8192 step 256
// CHECK: tt.load {{.*}} : tensor<256x64x!tt.ptr<i32>> -> tensor<256x64xi32>
// CHECK: tt.reduce {{.*}} axis = 0
// CHECK: tt.store {{.*}} : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
module {
  func.func @launch_generic(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: i32) {
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.divsi %arg2, %c128_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%1)) {
      %2 = tt.make_ptr {tile.source_arg = 0 : i32} : <i32>
      %3 = tt.make_ptr {tile.source_arg = 1 : i32} : <i32>
      func.call @launch_generic_block(%2, %3, %arg2) : (!tt.ptr<i32>, !tt.ptr<i32>, i32) -> ()
    }
    return
  }

  func.func @launch_generic_block(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: i32) attributes {tile.extracted_block, tile.source_func = @launch_generic} {
    %c8192 = arith.constant 8192 : index
    %c128 = arith.constant 128 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.make_range 0 to 128 : tensor<128xindex>
    %3 = tt.expand_dims %2, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %4 = tt.broadcast %3 : tensor<128x1xindex> -> tensor<128x8192xindex>
    %5 = tt.make_range 0 to 8192 : tensor<8192xindex>
    %6 = tt.expand_dims %5, 0 : tensor<8192xindex> -> tensor<1x8192xindex>
    %7 = tt.broadcast %6 : tensor<1x8192xindex> -> tensor<128x8192xindex>
    %8 = tt.splat %c8192 : index -> tensor<128x8192xindex>
    %9 = arith.muli %7, %8 : tensor<128x8192xindex>
    %10 = arith.addi %4, %9 : tensor<128x8192xindex>
    %11 = tt.splat %1 : index -> tensor<128x8192xindex>
    %12 = tt.splat %c128 : index -> tensor<128x8192xindex>
    %13 = arith.muli %11, %12 : tensor<128x8192xindex>
    %14 = arith.addi %10, %13 : tensor<128x8192xindex>
    %15 = tt.addptr %arg0, %14 : !tt.ptr<i32>, tensor<128x8192xindex> -> tensor<128x8192x!tt.ptr<i32>>
    %16 = tt.load %15 : tensor<128x8192x!tt.ptr<i32>> -> tensor<128x8192xi32>
    %17 = tt.reduce %16 axis = 1 {
    ^bb0(%lhs: i32, %rhs: i32):
      %22 = arith.addi %lhs, %rhs : i32
      tt.reduce.return %22 : i32
    } : (tensor<128x8192xi32>) -> tensor<128xi32>
    %18 = arith.muli %1, %c128 : index
    %19 = tt.splat %18 : index -> tensor<128xindex>
    %20 = arith.addi %2, %19 : tensor<128xindex>
    %21 = tt.addptr %arg1, %20 : !tt.ptr<i32>, tensor<128xindex> -> tensor<128x!tt.ptr<i32>>
    tt.store %21, %17 : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    return
  }
}
