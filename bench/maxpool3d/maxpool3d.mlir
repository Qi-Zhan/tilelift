#set = affine_set<(d0, d1)[s0] : (d0 + d1 * 8 - s0 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_maxpool3d(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c2_i32 = arith.constant 2 : i32
    %c8_i32 = arith.constant 8 : i32
    %c4_i32 = arith.constant 4 : i32
    %c7_i32 = arith.constant 7 : i32
    %c3_i32 = arith.constant 3 : i32
    %true = arith.constant true
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.index_cast %arg3 : i32 to index
    %1 = arith.divsi %arg2, %c2_i32 : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = arith.divsi %arg3, %c2_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.addi %1, %c7_i32 : i32
    %6 = arith.divsi %5, %c8_i32 : i32
    %7 = arith.addi %3, %c7_i32 : i32
    %8 = arith.divsi %7, %c8_i32 : i32
    %9 = arith.addi %arg4, %c3_i32 : i32
    %10 = arith.divsi %9, %c4_i32 : i32
    %11 = arith.index_cast %6 : i32 to index
    %12 = arith.index_cast %8 : i32 to index
    %13 = arith.index_cast %10 : i32 to index
    %14 = arith.index_cast %arg2 : i32 to index
    affine.parallel (%arg6, %arg7, %arg8) = (0, 0, 0) to (symbol(%11), symbol(%12), symbol(%13)) {
      "polygeist.noop"(%arg6, %arg7, %arg8) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %15 = arith.index_cast %arg7 : index to i32
      %16 = arith.muli %15, %c8_i32 : i32
      %17 = arith.index_cast %arg8 : index to i32
      %18 = arith.muli %17, %c4_i32 : i32
      affine.parallel (%arg9, %arg10, %arg11) = (0, 0, 0) to (8, 8, 4) {
        "polygeist.noop"(%arg9, %arg10, %arg11) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %19 = arith.index_cast %arg10 : index to i32
        %20 = arith.addi %16, %19 : i32
        %21 = arith.index_cast %arg11 : index to i32
        %22 = arith.addi %18, %21 : i32
        %23 = affine.if #set(%arg9, %arg6)[%2] -> i1 {
          affine.yield %true : i1
        } else {
          %26 = arith.cmpi sge, %20, %3 : i32
          affine.yield %26 : i1
        }
        %24 = scf.if %23 -> (i1) {
          scf.yield %true : i1
        } else {
          %26 = arith.cmpi sge, %22, %arg4 : i32
          scf.yield %26 : i1
        }
        %25 = arith.xori %24, %true : i1
        scf.if %25 {
          %26 = affine.for %arg12 = 0 to 2 iter_args(%arg13 = %cst) -> (f32) {
            %27 = affine.for %arg14 = 0 to 2 iter_args(%arg15 = %arg13) -> (f32) {
              %28 = affine.load %arg0[%arg14 + %arg9 * 2 + %arg6 * 16 + (%arg12 + %arg10 * 2 + %arg7 * 16 + (%arg11 + %arg8 * 4) * symbol(%0)) * symbol(%14)] : memref<?xf32>
              %29 = func.call @__nv_fmaxf(%arg15, %28) : (f32, f32) -> f32
              affine.yield %29 : f32
            }
            affine.yield %27 : f32
          }
          affine.store %26, %arg1[%arg9 + %arg6 * 8 + (%arg10 + %arg7 * 8 + (%arg11 + %arg8 * 4) * symbol(%4)) * symbol(%2)] : memref<?xf32>
        }
      }
    }
    return
  }
  func.func private @__nv_fmaxf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
