module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda"} {
  func.func @launch_hecbench_master_relu_grad_impl1(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.addi %arg3, %c1_i32 : i32
    %1 = arith.divsi %0, %c2_i32 : i32
    %2 = arith.addi %1, %c255_i32 : i32
    %3 = arith.divsi %2, %c256_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg4) = (0) to (symbol(%4)) {
      %5 = tt.make_ptr {tile.source_arg = 0 : i32} : <f16>
      %6 = tt.make_ptr {tile.source_arg = 1 : i32} : <f16>
      %7 = tt.make_ptr {tile.source_arg = 2 : i32} : <f16>
      func.call @launch_hecbench_master_relu_grad_impl1_block(%5, %6, %7, %arg3) : (!tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<f16>, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_relu_grad_impl1_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_relu_grad_impl1} {
    %c512 = arith.constant 512 : index
    %cst = arith.constant 0.000000e+00 : f16
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %1, %c512 : index
    %3 = tt.make_range 0 to 512 : tensor<512xindex>
    %4 = tt.splat %2 : index -> tensor<512xindex>
    %5 = arith.addi %3, %4 : tensor<512xindex>
    %6 = tt.addptr %arg2, %5 : !tt.ptr<f16>, tensor<512xindex> -> tensor<512x!tt.ptr<f16>>
    %7 = tt.addptr %arg1, %5 : !tt.ptr<f16>, tensor<512xindex> -> tensor<512x!tt.ptr<f16>>
    %8 = arith.index_cast %arg3 : i32 to index
    %9 = tt.splat %8 : index -> tensor<512xindex>
    %10 = arith.cmpi slt, %5, %9 : tensor<512xindex>
    %11 = tt.load %7 mask %10 : tensor<512xi1> : tensor<512x!tt.ptr<f16>> -> tensor<512xf16>
    %12 = tt.splat %cst : f16 -> tensor<512xf16>
    %13 = arith.cmpf ogt, %11, %12 : tensor<512xf16>
    %14 = tt.addptr %arg0, %5 : !tt.ptr<f16>, tensor<512xindex> -> tensor<512x!tt.ptr<f16>>
    %15 = tt.load %14 mask %10 : tensor<512xi1> : tensor<512x!tt.ptr<f16>> -> tensor<512xf16>
    %16 = arith.select %13, %15, %12 : tensor<512xi1>, tensor<512xf16>
    tt.store %6, %16 mask %10 : tensor<512xi1> : tensor<512x!tt.ptr<f16>>, tensor<512xf16>
    return
  }
}
