// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-conv-to-dot)' | %FileCheck %s --implicit-check-not="tensor<16x16xf32>"

// CHECK-LABEL: func.func @launch_hecbench_master_convolution3d_s1_f32_block
// CHECK: tt.get_program_id z
// CHECK: affine.for {{.*}} step 32
// CHECK: tt.dot {{.*}} : tensor<1x32xf32>, tensor<32x256xf32>, tensor<1x256xf32> -> tensor<1x256xf32>
// CHECK: tt.store {{.*}} : tensor<1x256xi1> : tensor<1x256x!tt.ptr<f32>>, tensor<1x256xf32>
func.func @launch_hecbench_master_convolution3d_s1_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block} {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = arith.index_cast %arg4 : i32 to index
  %1 = arith.index_cast %arg8 : i32 to index
  %2 = tt.make_range 0 to 16 : tensor<16xindex>
  %3 = tt.expand_dims %2, 1 : tensor<16xindex> -> tensor<16x1xindex>
  %4 = tt.broadcast %3 : tensor<16x1xindex> -> tensor<16x16xindex>
  %5 = tt.expand_dims %2, 0 : tensor<16xindex> -> tensor<1x16xindex>
  %6 = tt.broadcast %5 : tensor<1x16xindex> -> tensor<16x16xindex>
  %7 = arith.addi %4, %6 : tensor<16x16xindex>
  %8 = tt.splat %cst : f32 -> tensor<16x16xf32>
  %9 = arith.constant true
  %10 = tt.splat %9 : i1 -> tensor<16x16xi1>
  %11 = affine.for %arg9 = 0 to %0 iter_args(%arg10 = %8) -> (tensor<16x16xf32>) {
    %12 = affine.for %arg11 = 0 to %1 iter_args(%arg12 = %arg10) -> (tensor<16x16xf32>) {
      %13 = affine.for %arg13 = 0 to %1 iter_args(%arg14 = %arg12) -> (tensor<16x16xf32>) {
        %14 = tt.addptr %arg0, %7 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        %15 = tt.load %14 mask %10 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %16 = tt.addptr %arg1, %arg13 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %17 = tt.splat %16 : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
        %18 = tt.load %17 mask %10 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %19 = arith.mulf %15, %18 : tensor<16x16xf32>
        %20 = arith.addf %arg14, %19 : tensor<16x16xf32>
        affine.yield %20 : tensor<16x16xf32>
      }
      affine.yield %13 : tensor<16x16xf32>
    }
    affine.yield %12 : tensor<16x16xf32>
  }
  %21 = tt.addptr %arg2, %7 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
  tt.store %21, %11 mask %10 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
  return
}
