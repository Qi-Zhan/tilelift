#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 128 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_attention_merge_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %arg6: i32, %arg7: i32, %arg8: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0_i32 = arith.constant 0 : i32
    %c-8388608_i32 = arith.constant -8388608 : i32
    %cst = arith.constant 0x7F800000 : f32
    %c4 = arith.constant 4 : index
    %c0 = arith.constant 0 : index
    %c4_i32 = arith.constant 4 : i32
    %c127_i32 = arith.constant 127 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.divsi %arg8, %c4_i32 : i32
    %1 = arith.muli %arg6, %arg7 : i32
    %2 = arith.muli %1, %0 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.addi %2, %c127_i32 : i32
    %5 = arith.divsi %4, %c128_i32 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.index_cast %arg7 : i32 to index
    affine.parallel (%arg9) = (0) to (symbol(%6)) {
      "polygeist.noop"(%arg9, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %8 = arith.index_cast %arg9 : index to i32
      %9 = arith.muli %8, %c128_i32 : i32
      affine.parallel (%arg10) = (0) to (128) {
        "polygeist.noop"(%arg10, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %10 = arith.index_cast %arg10 : index to i32
        %11 = arith.addi %9, %10 : i32
        %12 = arith.remsi %11, %0 : i32
        %13 = arith.index_cast %12 : i32 to index
        %14 = arith.divsi %11, %0 : i32
        %15 = arith.remsi %14, %arg7 : i32
        %16 = arith.muli %15, %arg8 : i32
        %17 = arith.index_cast %16 : i32 to index
        %18 = arith.index_cast %14 : i32 to index
        %19 = arith.remsi %18, %7 : index
        %20 = arith.addi %19, %7 : index
        %21 = arith.cmpi slt, %19, %c0 : index
        %22 = arith.select %21, %20, %19 : index
        %23 = arith.divsi %14, %arg7 : i32
        %24 = arith.muli %23, %arg7 : i32
        %25 = arith.muli %24, %arg8 : i32
        %26 = arith.index_cast %25 : i32 to index
        %27 = arith.index_cast %24 : i32 to index
        affine.if #set(%arg10, %arg9)[%3] {
          %28 = arith.cmpi eq, %12, %c0_i32 : i32
          %29 = arith.muli %12, %c4_i32 : i32
          %30 = arith.addi %27, %22 : index
          %31 = memref.load %arg4[%30] : memref<?xf32>
          %32 = memref.load %arg5[%30] : memref<?xf32>
          %33 = func.call @__nv_uint_as_float(%c-8388608_i32) : (i32) -> f32
          %34 = math.absf %31 : f32
          %35 = arith.cmpf oeq, %34, %cst : f32
          %36 = arith.select %35, %33, %31 : f32
          %37 = math.absf %32 : f32
          %38 = arith.cmpf oeq, %37, %cst : f32
          %39 = arith.select %38, %33, %32 : f32
          %40 = func.call @__nv_fmaxf(%36, %39) : (f32, f32) -> f32
          %41 = arith.subf %36, %40 : f32
          %42 = arith.subf %39, %40 : f32
          %43 = math.exp %41 : f32
          %44 = math.exp %42 : f32
          %45 = arith.addf %43, %44 : f32
          %46 = arith.divf %43, %45 : f32
          %47 = arith.divf %44, %45 : f32
          %48 = arith.cmpi slt, %29, %arg8 : i32
          scf.if %48 {
            %49 = arith.muli %13, %c4 : index
            affine.for %arg11 = 0 to 4 {
              %50 = arith.addi %arg11, %49 : index
              %51 = arith.addi %50, %26 : index
              %52 = arith.addi %51, %17 : index
              %53 = memref.load %arg1[%52] : memref<?xf32>
              %54 = memref.load %arg2[%52] : memref<?xf32>
              %55 = arith.mulf %53, %46 : f32
              %56 = arith.mulf %54, %47 : f32
              %57 = arith.addf %55, %56 : f32
              memref.store %57, %arg0[%52] : memref<?xf32>
            }
          }
          scf.if %28 {
            %49 = func.call @__nv_logf(%45) : (f32) -> f32
            %50 = arith.addf %49, %40 : f32
            memref.store %50, %arg3[%30] : memref<?xf32>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_uint_as_float(i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_fmaxf(f32, f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_logf(f32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
