#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_concat_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.muli %arg3, %arg4 : i32
    %1 = arith.addi %arg5, %arg6 : i32
    %2 = arith.muli %0, %1 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.addi %2, %c255_i32 : i32
    %5 = arith.divsi %4, %c256_i32 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.index_cast %arg4 : i32 to index
    affine.parallel (%arg7) = (0) to (symbol(%6)) {
      "polygeist.noop"(%arg7, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %8 = arith.index_cast %arg7 : index to i32
      %9 = arith.muli %8, %c256_i32 : i32
      affine.parallel (%arg8) = (0) to (256) {
        "polygeist.noop"(%arg8, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %10 = arith.index_cast %arg8 : index to i32
        %11 = arith.addi %9, %10 : i32
        %12 = arith.index_cast %11 : i32 to index
        %13 = arith.divsi %11, %arg4 : i32
        %14 = arith.remsi %13, %1 : i32
        %15 = arith.cmpi slt, %14, %arg5 : i32
        %16 = scf.if %15 -> (i32) {
          scf.yield %14 : i32
        } else {
          %24 = arith.subi %14, %arg5 : i32
          scf.yield %24 : i32
        }
        %17 = arith.muli %16, %arg4 : i32
        %18 = arith.index_cast %17 : i32 to index
        %19 = arith.select %15, %arg5, %arg6 : i32
        %20 = arith.divsi %13, %1 : i32
        %21 = arith.muli %20, %19 : i32
        %22 = arith.muli %21, %arg4 : i32
        %23 = arith.index_cast %22 : i32 to index
        affine.if #set(%arg8, %arg7)[%3] {
          %24 = scf.if %15 -> (f32) {
            %25 = arith.addi %23, %18 : index
            %26 = arith.remsi %12, %7 : index
            %27 = arith.cmpi slt, %26, %c0 : index
            %28 = arith.addi %26, %7 : index
            %29 = arith.select %27, %28, %26 : index
            %30 = arith.addi %25, %29 : index
            %31 = memref.load %arg0[%30] : memref<?xf32>
            scf.yield %31 : f32
          } else {
            %25 = arith.addi %23, %18 : index
            %26 = arith.remsi %12, %7 : index
            %27 = arith.cmpi slt, %26, %c0 : index
            %28 = arith.addi %26, %7 : index
            %29 = arith.select %27, %28, %26 : index
            %30 = arith.addi %25, %29 : index
            %31 = memref.load %arg1[%30] : memref<?xf32>
            scf.yield %31 : f32
          }
          affine.store %24, %arg2[%arg8 + %arg7 * 256] : memref<?xf32>
        }
      }
    }
    return
  }
}
