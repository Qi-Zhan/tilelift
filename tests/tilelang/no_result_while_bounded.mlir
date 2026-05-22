// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s --implicit-check-not=unsupported

// CHECK-LABEL: def no_result_while_bounded(
// CHECK: with T.Kernel(1, threads=4) as block_x:
// CHECK: for _ in T.serial(3):
// CHECK-NEXT:             if

module {
  func.func @no_result_while_bounded(%out: memref<4xi1>) {
    %out_ptr = tt.make_ptr {tile.source_arg = 0 : i32} : <i1>
    func.call @no_result_while_bounded_block(%out_ptr) : (!tt.ptr<i1>) -> ()
    return
  }

  func.func @no_result_while_bounded_block(%out: !tt.ptr<i1>) attributes {tile.extracted_block, tile.source_func = @no_result_while_bounded} {
    %idx = tt.make_range 0 to 4 : tensor<4xindex>
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    %false = arith.constant false
    %state = tt.make_ptr {tile.alloc_shape = array<i64>, tile.alloca, tile.ptr_id = 0 : i64} : <i1>
    %state0 = tt.addptr %state, %c0 : !tt.ptr<i1>, index -> !tt.ptr<i1>
    tt.store %state0, %true : !tt.ptr<i1>, i1
    scf.while : () -> () {
      %cond = tt.load %state0 : !tt.ptr<i1> -> i1
      scf.condition(%cond)
    } do {
      tt.store %state0, %false : !tt.ptr<i1>, i1
      scf.yield
    }
    %value = tt.splat %false : i1 -> tensor<4xi1>
    %out_ptr = tt.addptr %out, %idx : !tt.ptr<i1>, tensor<4xindex> -> tensor<4x!tt.ptr<i1>>
    tt.store %out_ptr, %value : tensor<4x!tt.ptr<i1>>, tensor<4xi1>
    return
  }
}
