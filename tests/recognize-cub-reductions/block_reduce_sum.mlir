// RUN: %tilelift-opt %s --tilelift-recognize-cub-reductions | %FileCheck %s --implicit-check-not=llvm.intr.memset --implicit-check-not=polygeist.barrier --implicit-check-not="array<8 x f32>"

// CHECK-LABEL: func.func @cub_block_reduce_sum
// CHECK: %[[PARTIAL:.*]] = arith.sitofp
// CHECK: %[[REDUCED:.*]] = tt.block.reduce %[[PARTIAL]] mode = "bfly"
// CHECK: arith.addf
// CHECK: tt.reduce.return
// CHECK: affine.store %[[REDUCED]]

#set = affine_set<(d0) : (d0 == 0)>

module {
  func.func @cub_block_reduce_sum(%out: memref<1xf32>) attributes {tile.extracted_block} {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %undef = llvm.mlir.undef : f32
    affine.parallel (%tid) = (0) to (256) {
      %storage = memref.alloca() : memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>
      %tid_i32 = arith.index_cast %tid : index to i32
      %partial = arith.sitofp %tid_i32 : i32 to f32
      %storage_ptr = "polygeist.memref2pointer"(%storage) : (memref<1x!llvm.struct<(memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>, i32, i32, i32)>>) -> !llvm.ptr
      %flag = arith.cmpi eq, %c0_i32, %c0_i32 : i32
      scf.if %flag {
        %mem = llvm.load %storage_ptr : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
        %mem_ptr = "polygeist.memref2pointer"(%mem) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
        %lane_base = llvm.getelementptr %mem_ptr[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
        %slot = llvm.getelementptr %lane_base[0] : (!llvm.ptr) -> !llvm.ptr, f32
        llvm.store %undef, %slot : f32, !llvm.ptr
      }
      "polygeist.barrier"(%tid, %c0, %c0) : (index, index, index) -> ()
      %result = scf.if %flag -> (f32) {
        %mem0 = llvm.load %storage_ptr : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
        %mem_ptr0 = "polygeist.memref2pointer"(%mem0) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
        %lane_base0 = llvm.getelementptr %mem_ptr0[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
        %slot0 = llvm.getelementptr %lane_base0[1] : (!llvm.ptr) -> !llvm.ptr, f32
        %v0 = llvm.load %slot0 : !llvm.ptr -> f32
        %sum0 = arith.addf %undef, %v0 : f32
        %mem1 = llvm.load %storage_ptr : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
        %mem_ptr1 = "polygeist.memref2pointer"(%mem1) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
        %lane_base1 = llvm.getelementptr %mem_ptr1[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
        %slot1 = llvm.getelementptr %lane_base1[2] : (!llvm.ptr) -> !llvm.ptr, f32
        %v1 = llvm.load %slot1 : !llvm.ptr -> f32
        %sum1 = arith.addf %sum0, %v1 : f32
        %mem2 = llvm.load %storage_ptr : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
        %mem_ptr2 = "polygeist.memref2pointer"(%mem2) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
        %lane_base2 = llvm.getelementptr %mem_ptr2[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
        %slot2 = llvm.getelementptr %lane_base2[3] : (!llvm.ptr) -> !llvm.ptr, f32
        %v2 = llvm.load %slot2 : !llvm.ptr -> f32
        %sum2 = arith.addf %sum1, %v2 : f32
        %mem3 = llvm.load %storage_ptr : !llvm.ptr -> memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>
        %mem_ptr3 = "polygeist.memref2pointer"(%mem3) : (memref<?x!llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>>) -> !llvm.ptr
        %lane_base3 = llvm.getelementptr %mem_ptr3[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(array<8 x struct<(i8)>>, array<8 x f32>, f32)>
        %slot3 = llvm.getelementptr %lane_base3[4] : (!llvm.ptr) -> !llvm.ptr, f32
        %v3 = llvm.load %slot3 : !llvm.ptr -> f32
        %sum3 = arith.addf %sum2, %v3 : f32
        scf.yield %sum3 : f32
      } else {
        scf.yield %undef : f32
      }
      affine.if #set(%tid) {
        affine.store %result, %out[0] : memref<1xf32>
      }
    }
    return
  }
}
