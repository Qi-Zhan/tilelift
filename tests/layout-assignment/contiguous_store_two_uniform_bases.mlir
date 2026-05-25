// RUN: %tilelift-opt %s --pass-pipeline='builtin.module(tilelift-assign-layout)' | %FileCheck %s --implicit-check-not="tt.store {{.*}} : tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>"

// CHECK-LABEL: func.func @contiguous_store_two_uniform_bases
// CHECK: affine.for [[J:%[^ ]+]] = 0 to 2
// CHECK: [[J_SPLAT:%[^ ]+]] = tt.splat [[J]] : index -> tensor<128x8xindex>
// CHECK: [[J_OFF:%[^ ]+]] = arith.muli [[J_SPLAT]], {{%[^ ]+}} : tensor<128x8xindex>
// CHECK: [[PID_SPLAT:%[^ ]+]] = tt.splat {{%[^ ]+}} : index -> tensor<128x8xindex>
// CHECK: [[PID_OFF:%[^ ]+]] = arith.muli [[PID_SPLAT]], {{%[^ ]+}} : tensor<128x8xindex>
// CHECK: [[OFF:%[^ ]+]] = arith.addi {{%[^ ]+}}, [[PID_OFF]] : tensor<128x8xindex>
// CHECK: tt.addptr %arg0, [[OFF]] : !tt.ptr<f32>, tensor<128x8xindex> -> tensor<128x8x!tt.ptr<f32>>
// CHECK: tt.store {{.*}} : tensor<128x8x!tt.ptr<f32>>, tensor<128x8xf32>
func.func @contiguous_store_two_uniform_bases(%dst: !tt.ptr<f32>) attributes {tile.extracted_block} {
  %c2048 = arith.constant 2048 : index
  %c1024 = arith.constant 1024 : index
  %c8 = arith.constant 8 : index
  %cst = arith.constant 1.000000e+00 : f32
  %pid = tt.get_program_id x : i32
  %pid_idx = arith.index_cast %pid : i32 to index
  %row = tt.make_range 0 to 128 : tensor<128xindex>
  affine.for %j = 0 to 2 {
    %row_e = tt.expand_dims %row, 1 : tensor<128xindex> -> tensor<128x1xindex>
    %row_b = tt.broadcast %row_e : tensor<128x1xindex> -> tensor<128x8xindex>
    %c8s = tt.splat %c8 : index -> tensor<128x8xindex>
    %row_off = arith.muli %row_b, %c8s : tensor<128x8xindex>
    %j_s = tt.splat %j : index -> tensor<128x8xindex>
    %c1024s = tt.splat %c1024 : index -> tensor<128x8xindex>
    %j_off = arith.muli %j_s, %c1024s : tensor<128x8xindex>
    %base0 = arith.addi %row_off, %j_off : tensor<128x8xindex>
    %col = tt.make_range 0 to 8 : tensor<8xindex>
    %col_e = tt.expand_dims %col, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %col_b = tt.broadcast %col_e : tensor<1x8xindex> -> tensor<128x8xindex>
    %base1 = arith.addi %base0, %col_b : tensor<128x8xindex>
    %pid_s = tt.splat %pid_idx : index -> tensor<128x8xindex>
    %c2048s = tt.splat %c2048 : index -> tensor<128x8xindex>
    %pid_off = arith.muli %pid_s, %c2048s : tensor<128x8xindex>
    %off = arith.addi %base1, %pid_off : tensor<128x8xindex>
    %ptr = tt.addptr %dst, %off : !tt.ptr<f32>, tensor<128x8xindex> -> tensor<128x8x!tt.ptr<f32>>
    %value = tt.splat %cst : f32 -> tensor<128x8xf32>
    tt.store %ptr, %value : tensor<128x8x!tt.ptr<f32>>, tensor<128x8xf32>
  }
  return
}
