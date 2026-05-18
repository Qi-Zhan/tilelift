#set = affine_set<(d0, d1)[s0, s1] : (-d0 + s0 - 1 >= 0, d1 * -8 + s1 - d0 floordiv 32 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_softmax_online2_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c32_i32 = arith.constant 32 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %c31_i32 = arith.constant 31 : i32
    %c32 = arith.constant 32 : index
    %cst = arith.constant 0.000000e+00 : f32
    %c16_i32 = arith.constant 16 : i32
    %c0_i32 = arith.constant 0 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c1_i32 = arith.constant 1 : i32
    %c8_i32 = arith.constant 8 : i32
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = arith.muli %arg2, %c32_i32 : i32
    %2 = arith.addi %1, %c255_i32 : i32
    %3 = arith.divsi %2, %c256_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%4)) {
      "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %6 = arith.index_cast %arg4 : index to i32
      %7 = arith.muli %6, %c8_i32 : i32
      affine.parallel (%arg5) = (0) to (256) {
        "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %8 = arith.remsi %arg5, %c32 : index
        %9 = arith.addi %8, %c32 : index
        %10 = arith.cmpi slt, %8, %c0 : index
        %11 = arith.select %10, %9, %8 : index
        %12 = arith.index_cast %arg5 : index to i32
        %13 = arith.divsi %12, %c32_i32 : i32
        %14 = arith.addi %7, %13 : i32
        %15 = arith.muli %14, %arg3 : i32
        %16 = arith.index_cast %15 : i32 to index
        affine.if #set(%arg5, %arg4)[%5, %0] {
          %17 = func.call @__builtin_inff() : () -> f32
          %18 = arith.negf %17 : f32
          %19:2 = scf.for %arg6 = %11 to %5 step %c32 iter_args(%arg7 = %cst, %arg8 = %18) -> (f32, f32) {
            %23 = arith.addi %arg6, %16 : index
            %24 = memref.load %arg1[%23] : memref<?xf32>
            %25 = func.call @__nv_fmaxf(%arg8, %24) : (f32, f32) -> f32
            %26 = arith.subf %arg8, %25 : f32
            %27 = math.exp %26 : f32
            %28 = arith.mulf %arg7, %27 : f32
            %29 = memref.load %arg1[%23] : memref<?xf32>
            %30 = arith.subf %29, %25 : f32
            %31 = math.exp %30 : f32
            %32 = arith.addf %28, %31 : f32
            scf.yield %32, %25 : f32, f32
          }
          %20:3 = scf.while (%arg6 = %c16_i32, %arg7 = %19#0, %arg8 = %19#1) : (i32, f32, f32) -> (f32, f32, i32) {
            %23 = arith.cmpi sgt, %arg6, %c0_i32 : i32
            scf.condition(%23) %arg7, %arg8, %arg6 : f32, f32, i32
          } do {
          ^bb0(%arg6: f32, %arg7: f32, %arg8: i32):
            func.call @__nvvm_bar_warp_sync(%c-1_i32) : (i32) -> ()
            %23 = func.call @__nvvm_shfl_sync_down_f32(%c-1_i32, %arg7, %arg8, %c31_i32) : (i32, f32, i32, i32) -> f32
            %24 = func.call @__nvvm_shfl_sync_down_f32(%c-1_i32, %arg6, %arg8, %c31_i32) : (i32, f32, i32, i32) -> f32
            %25 = arith.cmpf ogt, %23, %arg7 : f32
            %26 = arith.select %25, %23, %arg7 : f32
            %27:2 = scf.if %25 -> (f32, f32) {
              %30 = arith.subf %arg7, %23 : f32
              %31 = math.exp %30 : f32
              %32 = arith.mulf %arg6, %31 : f32
              scf.yield %24, %32 : f32, f32
            } else {
              %30 = arith.subf %23, %arg7 : f32
              %31 = math.exp %30 : f32
              %32 = arith.mulf %24, %31 : f32
              scf.yield %32, %arg6 : f32, f32
            }
            %28 = arith.addf %27#1, %27#0 : f32
            %29 = arith.shrsi %arg8, %c1_i32 : i32
            scf.yield %29, %28, %26 : i32, f32, f32
          }
          %21 = func.call @__nvvm_shfl_sync_idx_f32(%c-1_i32, %20#1, %c0_i32, %c31_i32) : (i32, f32, i32, i32) -> f32
          %22 = func.call @__nvvm_shfl_sync_idx_f32(%c-1_i32, %20#0, %c0_i32, %c31_i32) : (i32, f32, i32, i32) -> f32
          scf.for %arg6 = %11 to %5 step %c32 {
            %23 = arith.addi %arg6, %16 : index
            %24 = memref.load %arg1[%23] : memref<?xf32>
            %25 = arith.subf %24, %21 : f32
            %26 = math.exp %25 : f32
            %27 = arith.divf %26, %22 : f32
            memref.store %27, %arg0[%23] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__builtin_inff() -> f32 attributes {llvm.linkage = #llvm.linkage<external>}
  func.func private @__nv_fmaxf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_bar_warp_sync(i32) attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_shfl_sync_down_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nvvm_shfl_sync_idx_f32(i32, f32, i32, i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
