#set = affine_set<(d0, d1)[s0] : (-d0 - d1 * 256 + s0 - 1 >= 0)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_f8cast_ref_e4m3_f32_u8(%arg0: memref<?xi8>, %arg1: memref<?xf32>, %arg2: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c0 = arith.constant 0 : index
    %c1139802112_i32 = arith.constant 1139802112 : i32
    %c1182793728_i32 = arith.constant 1182793728 : i32
    %c-2147483648_i32 = arith.constant -2147483648 : i32
    %c127_i8 = arith.constant 127 : i8
    %c1015021568_i32 = arith.constant 1015021568 : i32
    %c20_i32 = arith.constant 20 : i32
    %c1_i32 = arith.constant 1 : i32
    %c24_i32 = arith.constant 24 : i32
    %c-1006108673_i32 = arith.constant -1006108673 : i32
    %c-1182793728_i32 = arith.constant -1182793728 : i32
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = arith.addi %arg2, %c255_i32 : i32
    %2 = arith.divsi %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    affine.parallel (%arg3) = (0) to (symbol(%3)) {
      "polygeist.noop"(%arg3, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg4) = (0) to (256) {
        "polygeist.noop"(%arg4, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.if #set(%arg4, %arg3)[%0] {
          %4 = affine.load %arg1[%arg4 + %arg3 * 256] : memref<?xf32>
          %5 = func.call @__nv_float_as_uint(%4) : (f32) -> i32
          %6 = arith.andi %5, %c-2147483648_i32 : i32
          %7 = arith.xori %5, %6 : i32
          %8 = arith.cmpi sge, %7, %c1139802112_i32 : i32
          %9 = scf.if %8 -> (i8) {
            scf.yield %c127_i8 : i8
          } else {
            %13 = arith.cmpi slt, %7, %c1015021568_i32 : i32
            %14 = scf.if %13 -> (i8) {
              %15 = func.call @__nv_uint_as_float(%7) : (i32) -> f32
              %16 = func.call @__nv_uint_as_float(%c1182793728_i32) : (i32) -> f32
              %17 = arith.addf %15, %16 : f32
              %18 = func.call @__nv_float_as_uint(%17) : (f32) -> i32
              %19 = arith.addi %18, %c-1182793728_i32 : i32
              %20 = arith.trunci %19 : i32 to i8
              scf.yield %20 : i8
            } else {
              %15 = arith.shrsi %7, %c20_i32 : i32
              %16 = arith.andi %15, %c1_i32 : i32
              %17 = arith.trunci %16 : i32 to i8
              %18 = arith.addi %7, %c-1006108673_i32 : i32
              %19 = arith.extsi %17 : i8 to i32
              %20 = arith.addi %18, %19 : i32
              %21 = arith.shrsi %20, %c20_i32 : i32
              %22 = arith.trunci %21 : i32 to i8
              scf.yield %22 : i8
            }
            scf.yield %14 : i8
          }
          %10 = arith.shrui %6, %c24_i32 : i32
          %11 = arith.trunci %10 : i32 to i8
          %12 = arith.ori %9, %11 : i8
          affine.store %12, %arg0[%arg4 + %arg3 * 256] : memref<?xi8>
        }
      }
    }
    return
  }
  func.func private @__nv_float_as_uint(f32) -> i32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_uint_as_float(i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
