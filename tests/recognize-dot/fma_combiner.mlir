// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-recognize-dot)' | %FileCheck %s --implicit-check-not=math.fma

// CHECK-LABEL: func.func @fma_dot_combiner
// CHECK: tt.dot {{.*}} : tensor<32x32xf32>, tensor<32x32xf32>, tensor<32x32xf32> -> tensor<32x32xf32>

module {
  func.func @fma_dot_combiner(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg4: i32, %arg5: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c-32 = arith.constant -32 : index
    %c32 = arith.constant 32 : index
    %c31_i32 = arith.constant 31 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg4 : i32 to index
    %5 = arith.addi %arg5, %c31_i32 : i32
    %6 = arith.divsi %5, %c32_i32 : i32
    %7 = arith.index_cast %6 : i32 to index
    %8 = arith.muli %2, %c32_i32 : i32
    %9 = tt.make_range 0 to 32 : tensor<32xindex>
    %10 = tt.expand_dims %9, 1 : tensor<32xindex> -> tensor<32x1xindex>
    %11 = tt.broadcast %10 : tensor<32x1xindex> -> tensor<32x32xindex>
    %12 = tt.expand_dims %9, 0 : tensor<32xindex> -> tensor<1x32xindex>
    %13 = tt.broadcast %12 : tensor<1x32xindex> -> tensor<32x32xindex>
    %14 = tt.splat %c32 : index -> tensor<32x32xindex>
    %15 = tt.splat %cst : f32 -> tensor<32x32xf32>
    %16 = affine.for %arg6 = 0 to %7 iter_args(%arg7 = %15) -> (tensor<32x32xf32>) {
      %32 = arith.index_cast %13 : tensor<32x32xindex> to tensor<32x32xi32>
      %33 = tt.splat %c32_i32 : i32 -> tensor<32x32xi32>
      %34 = arith.muli %32, %33 : tensor<32x32xi32>
      %35 = arith.index_cast %11 : tensor<32x32xindex> to tensor<32x32xi32>
      %36 = arith.addi %34, %35 : tensor<32x32xi32>
      %37 = arith.index_cast %36 : tensor<32x32xi32> to tensor<32x32xindex>
      %38 = arith.divsi %37, %14 : tensor<32x32xindex>
      %39 = tt.splat %c-32 : index -> tensor<32x32xindex>
      %40 = arith.muli %38, %39 : tensor<32x32xindex>
      %41 = arith.divsi %36, %33 : tensor<32x32xi32>
      %42 = tt.splat %8 : i32 -> tensor<32x32xi32>
      %43 = arith.addi %42, %41 : tensor<32x32xi32>
      %44 = tt.splat %arg5 : i32 -> tensor<32x32xi32>
      %45 = arith.muli %43, %44 : tensor<32x32xi32>
      %46 = arith.index_cast %45 : tensor<32x32xi32> to tensor<32x32xindex>
      %47 = arith.muli %arg6, %c32 : index
      %48 = tt.splat %47 : index -> tensor<32x32xindex>
      %49 = arith.addi %48, %46 : tensor<32x32xindex>
      %50 = arith.addi %49, %37 : tensor<32x32xindex>
      %51 = arith.addi %50, %40 : tensor<32x32xindex>
      %52 = tt.addptr %arg0, %51 : !tt.ptr<f32>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f32>>
      %53 = tt.load %52 : tensor<32x32x!tt.ptr<f32>> -> tensor<32x32xf32>
      %54 = arith.muli %1, %c32 : index
      %55 = tt.splat %54 : index -> tensor<32x32xindex>
      %56 = arith.addi %11, %55 : tensor<32x32xindex>
      %57 = arith.divsi %11, %14 : tensor<32x32xindex>
      %58 = arith.muli %57, %39 : tensor<32x32xindex>
      %59 = arith.addi %56, %58 : tensor<32x32xindex>
      %60 = arith.addi %48, %13 : tensor<32x32xindex>
      %61 = arith.addi %60, %57 : tensor<32x32xindex>
      %62 = tt.splat %4 : index -> tensor<32x32xindex>
      %63 = arith.muli %61, %62 : tensor<32x32xindex>
      %64 = arith.addi %59, %63 : tensor<32x32xindex>
      %65 = tt.addptr %arg1, %64 : !tt.ptr<f32>, tensor<32x32xindex> -> tensor<32x32x!tt.ptr<f32>>
      %66 = tt.load %65 : tensor<32x32x!tt.ptr<f32>> -> tensor<32x32xf32>
      %67 = affine.for %arg8 = 0 to 32 iter_args(%arg9 = %arg7) -> (tensor<32x32xf32>) {
        %68 = tt.trans %53 [1, 0] : tensor<32x32xf32> -> tensor<32x32xf32>
        %69 = tt.extract %68[%arg8] : tensor<32x32xf32> -> tensor<32xf32>
        %70 = tt.expand_dims %69, 0 : tensor<32xf32> -> tensor<1x32xf32>
        %71 = tt.broadcast %70 : tensor<1x32xf32> -> tensor<32x32xf32>
        %72 = tt.extract %66[%arg8] : tensor<32x32xf32> -> tensor<32xf32>
        %73 = tt.expand_dims %72, 1 : tensor<32xf32> -> tensor<32x1xf32>
        %74 = tt.broadcast %73 : tensor<32x1xf32> -> tensor<32x32xf32>
        %75 = math.fma %71, %74, %arg9 : tensor<32x32xf32>
        affine.yield %75 : tensor<32x32xf32>
      }
      affine.yield %67 : tensor<32x32xf32>
    }
    return
  }
}
