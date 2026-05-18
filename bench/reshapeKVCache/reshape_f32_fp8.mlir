module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  llvm.mlir.global internal constant @str3("uint8_t scaled_vec_conversion(const float &, const float, const __nv_fp8_interpretation_t)\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @str2("Tout scaled_convert(const Tin &, const float) [Tout = unsigned char, Tin = float, kv_dt = Fp8KVCacheDataType::kFp8E4M3]\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @str1("bench/reshapeKVCache/utils.h\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @str0("false\00") {addr_space = 0 : i32}
  func.func @launch_hecbench_master_reshape_kv_cache_f32_fp8(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xi8>, %arg3: memref<?xi8>, %arg4: memref<?xi64>, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: f32, %arg11: f32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c131072_i64 = arith.constant 131072 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c256_i32 = arith.constant 256 : i32
    %c32 = arith.constant 32 : index
    %c8_i64 = arith.constant 8 : i64
    %c32_i64 = arith.constant 32 : i64
    %c512_i32 = arith.constant 512 : i32
    %c16_i32 = arith.constant 16 : i32
    %c-1182793728_i32 = arith.constant -1182793728 : i32
    %c-1006108673_i32 = arith.constant -1006108673 : i32
    %c24_i32 = arith.constant 24 : i32
    %c1_i32 = arith.constant 1 : i32
    %c20_i32 = arith.constant 20 : i32
    %c1015021568_i32 = arith.constant 1015021568 : i32
    %c127_i8 = arith.constant 127 : i8
    %c-2147483648_i32 = arith.constant -2147483648 : i32
    %c1182793728_i32 = arith.constant 1182793728 : i32
    %c1139802112_i32 = arith.constant 1139802112 : i32
    %c0_i64 = arith.constant 0 : i64
    %c0 = arith.constant 0 : index
    affine.parallel (%arg12) = (0) to (1024) {
      "polygeist.noop"(%arg12, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      %0 = affine.load %arg4[%arg12] : memref<?xi64>
      %1 = arith.cmpi sge, %0, %c0_i64 : i64
      %2 = arith.divsi %0, %c32_i64 : i64
      %3 = arith.remsi %0, %c32_i64 : i64
      %4 = arith.muli %3, %c8_i64 : i64
      %5 = arith.index_cast %4 : i64 to index
      %6 = arith.index_cast %3 : i64 to index
      %7 = arith.muli %2, %c131072_i64 : i64
      %8 = arith.index_cast %7 : i64 to index
      affine.parallel (%arg13) = (0) to (512) {
        "polygeist.noop"(%arg13, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        %9 = arith.index_cast %arg13 : index to i32
        %10 = arith.divsi %9, %c16_i32 : i32
        %11 = arith.muli %10, %c4096_i32 : i32
        %12 = arith.index_cast %11 : i32 to index
        %13 = arith.remsi %9, %c16_i32 : i32
        %14 = arith.muli %13, %c256_i32 : i32
        %15 = arith.index_cast %14 : i32 to index
        %16 = arith.cmpi slt, %9, %c512_i32 : i32
        %17 = arith.andi %1, %16 : i1
        scf.if %17 {
          affine.for %arg14 = 0 to 8 {
            %21 = affine.load %arg0[%arg12 * 4096 + %arg14 + %arg13 * 8] : memref<?xf32>
            %22 = arith.divf %21, %arg10 : f32
            %23 = func.call @__nv_float_as_uint(%22) : (f32) -> i32
            %24 = arith.andi %23, %c-2147483648_i32 : i32
            %25 = arith.xori %23, %24 : i32
            %26 = arith.cmpi sge, %25, %c1139802112_i32 : i32
            %27 = scf.if %26 -> (i8) {
              scf.yield %c127_i8 : i8
            } else {
              %35 = arith.cmpi slt, %25, %c1015021568_i32 : i32
              %36 = scf.if %35 -> (i8) {
                %37 = func.call @__nv_uint_as_float(%25) : (i32) -> f32
                %38 = func.call @__nv_uint_as_float(%c1182793728_i32) : (i32) -> f32
                %39 = arith.addf %37, %38 : f32
                %40 = func.call @__nv_float_as_uint(%39) : (f32) -> i32
                %41 = arith.addi %40, %c-1182793728_i32 : i32
                %42 = arith.trunci %41 : i32 to i8
                scf.yield %42 : i8
              } else {
                %37 = arith.shrsi %25, %c20_i32 : i32
                %38 = arith.andi %37, %c1_i32 : i32
                %39 = arith.trunci %38 : i32 to i8
                %40 = arith.addi %25, %c-1006108673_i32 : i32
                %41 = arith.extsi %39 : i8 to i32
                %42 = arith.addi %40, %41 : i32
                %43 = arith.shrsi %42, %c20_i32 : i32
                %44 = arith.trunci %43 : i32 to i8
                scf.yield %44 : i8
              }
              scf.yield %36 : i8
            }
            %28 = arith.shrui %24, %c24_i32 : i32
            %29 = arith.trunci %28 : i32 to i8
            %30 = arith.ori %27, %29 : i8
            %31 = arith.addi %arg14, %5 : index
            %32 = arith.addi %31, %15 : index
            %33 = arith.addi %32, %12 : index
            %34 = arith.addi %33, %8 : index
            memref.store %30, %arg2[%34] : memref<?xi8>
          }
          %18 = arith.addi %8, %12 : index
          %19 = arith.addi %18, %15 : index
          %20 = arith.addi %19, %6 : index
          affine.for %arg14 = 0 to 8 {
            %21 = affine.load %arg1[%arg14 + %arg13 * 8 + %arg12 * 4096] : memref<?xf32>
            %22 = arith.divf %21, %arg11 : f32
            %23 = func.call @__nv_float_as_uint(%22) : (f32) -> i32
            %24 = arith.andi %23, %c-2147483648_i32 : i32
            %25 = arith.xori %23, %24 : i32
            %26 = arith.cmpi sge, %25, %c1139802112_i32 : i32
            %27 = scf.if %26 -> (i8) {
              scf.yield %c127_i8 : i8
            } else {
              %33 = arith.cmpi slt, %25, %c1015021568_i32 : i32
              %34 = scf.if %33 -> (i8) {
                %35 = func.call @__nv_uint_as_float(%25) : (i32) -> f32
                %36 = func.call @__nv_uint_as_float(%c1182793728_i32) : (i32) -> f32
                %37 = arith.addf %35, %36 : f32
                %38 = func.call @__nv_float_as_uint(%37) : (f32) -> i32
                %39 = arith.addi %38, %c-1182793728_i32 : i32
                %40 = arith.trunci %39 : i32 to i8
                scf.yield %40 : i8
              } else {
                %35 = arith.shrsi %25, %c20_i32 : i32
                %36 = arith.andi %35, %c1_i32 : i32
                %37 = arith.trunci %36 : i32 to i8
                %38 = arith.addi %25, %c-1006108673_i32 : i32
                %39 = arith.extsi %37 : i8 to i32
                %40 = arith.addi %38, %39 : i32
                %41 = arith.shrsi %40, %c20_i32 : i32
                %42 = arith.trunci %41 : i32 to i8
                scf.yield %42 : i8
              }
              scf.yield %34 : i8
            }
            %28 = arith.shrui %24, %c24_i32 : i32
            %29 = arith.trunci %28 : i32 to i8
            %30 = arith.ori %27, %29 : i8
            %31 = arith.muli %arg14, %c32 : index
            %32 = arith.addi %31, %20 : index
            memref.store %30, %arg3[%32] : memref<?xi8>
          }
        }
      }
    }
    return
  }
  func.func private @__nv_float_as_uint(f32) -> i32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
  func.func private @__nv_uint_as_float(i32) -> f32 attributes {llvm.linkage = #llvm.linkage<external>, polygeist.device_only_func = "1"}
}
