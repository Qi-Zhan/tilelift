#map = affine_map<(d0) -> ((-d0 + 6160) floordiv 1024)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_quant_vllm_static_scaled_f32(%arg0: memref<?xf32>, %arg1: memref<?xi8>, %arg2: i32, %arg3: i32, %arg4: f32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 1.270000e+02 : f32
    %cst_0 = arith.constant -1.280000e+02 : f32
    %c0 = arith.constant 0 : index
    %0 = arith.index_cast %arg3 : i32 to index
    affine.parallel (%arg5) = (0) to (symbol(%0)) {
      "polygeist.noop"(%arg5, %c0, %c0) {polygeist.noop_type = "gpu_kernel.block"} : (index, index, index) -> ()
      affine.parallel (%arg6) = (0) to (1024) {
        "polygeist.noop"(%arg6, %c0, %c0) {polygeist.noop_type = "gpu_kernel.thread"} : (index, index, index) -> ()
        affine.for %arg7 = 0 to #map(%arg6) {
          %1 = affine.load %arg0[%arg6 + %arg5 * 5137 + %arg7 * 1024] : memref<?xf32>
          %2 = arith.divf %1, %arg4 : f32
          %3 = func.call @nearbyintf(%2) : (f32) -> f32
          %4 = arith.cmpf olt, %3, %cst_0 : f32
          %5 = arith.select %4, %cst_0, %3 : f32
          %6 = arith.cmpf ogt, %5, %cst : f32
          %7 = arith.select %6, %cst, %5 : f32
          %8 = arith.fptosi %7 : f32 to i8
          affine.store %8, %arg1[%arg6 + %arg5 * 5137 + %arg7 * 1024] : memref<?xi8>
        }
      }
    }
    return
  }
  func.func private @nearbyintf(f32) -> f32
}
