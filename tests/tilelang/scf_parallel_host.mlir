// RUN: %tilelift-opt %s --tile-print-tilelang -o - | %FileCheck %s --implicit-check-not=unsupported

// CHECK-LABEL: def scf_parallel_host(
// CHECK: with T.Kernel({{v[0-9]+}}, threads=128) as block_x:
// CHECK-NOT: T.ceildiv

module {
  func.func @scf_parallel_host(%arg0: i32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.parallel (%block) = (%c0) to (%c1) step (%c1) {
      func.call @scf_parallel_host_block(%arg0) : (i32) -> ()
      scf.yield
    }
    return
  }

  func.func @scf_parallel_host_block(%arg0: i32) attributes {tile.extracted_block, tile.source_func = @scf_parallel_host} {
    %sum = arith.addi %arg0, %arg0 : i32
    return
  }
}
