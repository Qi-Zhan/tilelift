module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c128_i32 = arith.constant 128 : i32
    %c127_i32 = arith.constant 127 : i32
    %0 = arith.addi %arg4, %c127_i32 : i32
    %1 = arith.divsi %0, %c128_i32 : i32
    %2 = arith.addi %arg3, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f16>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f16>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f16>
      func.call @launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<f16>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf} {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c6 = arith.constant 6 : index
    %c5 = arith.constant 5 : index
    %c4 = arith.constant 4 : index
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %c8 = arith.constant 8 : index
    %c7 = arith.constant 7 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    %5 = arith.index_cast %arg4 : i32 to index
    %6 = arith.muli %0, %c128_i32 : i32
    %7 = tt.make_range 0 to 16 : tensor<16xindex>
    %8 = tt.expand_dims %7, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %9 = tt.broadcast %8 : tensor<16x1xindex> -> tensor<16x16xindex>
    %10 = tt.expand_dims %7, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %11 = tt.broadcast %10 : tensor<1x16xindex> -> tensor<16x16xindex>
    %12 = tt.splat %cst : f32 -> tensor<16x16xf32>
    %13 = tt.expand_dims %12, 2 : tensor<16x16xf32> -> tensor<16x16x1xf32>
    %14 = tt.expand_dims %13, 3 : tensor<16x16x1xf32> -> tensor<16x16x1x1xf32>
    %15 = tt.broadcast %14 : tensor<16x16x1x1xf32> -> tensor<16x16x8x8xf32>
    %16 = arith.muli %3, %c128 : index
    %17 = arith.subi %16, %4 : index
    %18 = arith.cmpi sge, %17, %c0 : index
    %19 = arith.cmpi sge, %6, %arg4 : i32
    %20 = arith.cmpi slt, %17, %c0 : index
    %21 = arith.andi %20, %19 : i1
    %22 = arith.ori %18, %21 : i1
    %23 = arith.xori %22, %true : i1
    %24 = tt.splat %23 : i1 -> tensor<16x16xi1>
    %25 = tt.splat %c1 : index -> tensor<16x16xindex>
    %26 = tt.splat %c2 : index -> tensor<16x16xindex>
    %27 = tt.splat %c3 : index -> tensor<16x16xindex>
    affine.for %arg6 = 0 to 8 {
      %28 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %29 = arith.truncf %28 : tensor<16x16xf32> to tensor<16x16xf16>
      %30 = tt.splat %c8 : index -> tensor<16x16xindex>
      %31 = arith.muli %9, %30 : tensor<16x16xindex>
      %32 = arith.muli %1, %c128 : index
      %33 = tt.splat %32 : index -> tensor<16x16xindex>
      %34 = arith.addi %31, %33 : tensor<16x16xindex>
      %35 = arith.muli %11, %30 : tensor<16x16xindex>
      %36 = tt.splat %arg6 : index -> tensor<16x16xindex>
      %37 = arith.addi %36, %35 : tensor<16x16xindex>
      %38 = tt.splat %16 : index -> tensor<16x16xindex>
      %39 = arith.addi %37, %38 : tensor<16x16xindex>
      %40 = tt.splat %5 : index -> tensor<16x16xindex>
      %41 = arith.muli %39, %40 : tensor<16x16xindex>
      %42 = arith.addi %34, %41 : tensor<16x16xindex>
      %43 = tt.addptr %arg2, %42 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %43, %29 mask %24 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %44 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %45 = arith.truncf %44 : tensor<16x16xf32> to tensor<16x16xf16>
      %46 = arith.addi %42, %25 : tensor<16x16xindex>
      %47 = tt.addptr %arg2, %46 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %47, %45 mask %24 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %48 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %49 = arith.truncf %48 : tensor<16x16xf32> to tensor<16x16xf16>
      %50 = arith.addi %42, %26 : tensor<16x16xindex>
      %51 = tt.addptr %arg2, %50 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %51, %49 mask %24 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %52 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %53 = arith.truncf %52 : tensor<16x16xf32> to tensor<16x16xf16>
      %54 = arith.addi %42, %27 : tensor<16x16xindex>
      %55 = tt.addptr %arg2, %54 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %55, %53 mask %24 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %56 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %57 = arith.truncf %56 : tensor<16x16xf32> to tensor<16x16xf16>
      %58 = tt.splat %c4 : index -> tensor<16x16xindex>
      %59 = arith.addi %42, %58 : tensor<16x16xindex>
      %60 = tt.addptr %arg2, %59 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %60, %57 mask %24 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %61 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %62 = arith.truncf %61 : tensor<16x16xf32> to tensor<16x16xf16>
      %63 = tt.splat %c5 : index -> tensor<16x16xindex>
      %64 = arith.addi %42, %63 : tensor<16x16xindex>
      %65 = tt.addptr %arg2, %64 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %65, %62 mask %24 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %66 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %67 = arith.truncf %66 : tensor<16x16xf32> to tensor<16x16xf16>
      %68 = tt.splat %c6 : index -> tensor<16x16xindex>
      %69 = arith.addi %42, %68 : tensor<16x16xindex>
      %70 = tt.addptr %arg2, %69 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %70, %67 mask %24 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %71 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %72 = arith.truncf %71 : tensor<16x16xf32> to tensor<16x16xf16>
      %73 = tt.splat %c7 : index -> tensor<16x16xindex>
      %74 = arith.addi %42, %73 : tensor<16x16xindex>
      %75 = tt.addptr %arg2, %74 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %75, %72 mask %24 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
    }
    return
  }
}
