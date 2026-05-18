#map = affine_map<()[s0] -> (s0 + 4)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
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
      func.call @launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<f16>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf} {
    %c67 = arith.constant 67 : index
    %c66 = arith.constant 66 : index
    %c65 = arith.constant 65 : index
    %c128 = arith.constant 128 : index
    %c64 = arith.constant 64 : index
    %c6 = arith.constant 6 : index
    %c5 = arith.constant 5 : index
    %c4 = arith.constant 4 : index
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %c7 = arith.constant 7 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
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
    affine.for %arg6 = 0 to 4 {
      %24 = tt.splat %c64 : index -> tensor<16x16xindex>
      %25 = tt.splat %23 : i1 -> tensor<16x16xi1>
      %26 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %27 = arith.truncf %26 : tensor<16x16xf32> to tensor<16x16xf16>
      %28 = tt.splat %c4 : index -> tensor<16x16xindex>
      %29 = arith.muli %9, %28 : tensor<16x16xindex>
      %30 = arith.muli %1, %c128 : index
      %31 = tt.splat %30 : index -> tensor<16x16xindex>
      %32 = arith.addi %29, %31 : tensor<16x16xindex>
      %33 = arith.muli %11, %28 : tensor<16x16xindex>
      %34 = tt.splat %arg6 : index -> tensor<16x16xindex>
      %35 = arith.addi %34, %33 : tensor<16x16xindex>
      %36 = tt.splat %16 : index -> tensor<16x16xindex>
      %37 = arith.addi %35, %36 : tensor<16x16xindex>
      %38 = tt.splat %5 : index -> tensor<16x16xindex>
      %39 = arith.muli %37, %38 : tensor<16x16xindex>
      %40 = arith.addi %32, %39 : tensor<16x16xindex>
      %41 = tt.addptr %arg2, %40 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %41, %27 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %42 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %43 = arith.truncf %42 : tensor<16x16xf32> to tensor<16x16xf16>
      %44 = tt.splat %c1 : index -> tensor<16x16xindex>
      %45 = arith.addi %40, %44 : tensor<16x16xindex>
      %46 = tt.addptr %arg2, %45 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %46, %43 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %47 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %48 = arith.truncf %47 : tensor<16x16xf32> to tensor<16x16xf16>
      %49 = tt.splat %c2 : index -> tensor<16x16xindex>
      %50 = arith.addi %40, %49 : tensor<16x16xindex>
      %51 = tt.addptr %arg2, %50 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %51, %48 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %52 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %53 = arith.truncf %52 : tensor<16x16xf32> to tensor<16x16xf16>
      %54 = tt.splat %c3 : index -> tensor<16x16xindex>
      %55 = arith.addi %40, %54 : tensor<16x16xindex>
      %56 = tt.addptr %arg2, %55 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %56, %53 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %57 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %58 = arith.truncf %57 : tensor<16x16xf32> to tensor<16x16xf16>
      %59 = arith.addi %40, %24 : tensor<16x16xindex>
      %60 = tt.addptr %arg2, %59 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %60, %58 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %61 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %62 = arith.truncf %61 : tensor<16x16xf32> to tensor<16x16xf16>
      %63 = tt.splat %c65 : index -> tensor<16x16xindex>
      %64 = arith.addi %40, %63 : tensor<16x16xindex>
      %65 = tt.addptr %arg2, %64 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %65, %62 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %66 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %67 = arith.truncf %66 : tensor<16x16xf32> to tensor<16x16xf16>
      %68 = tt.splat %c66 : index -> tensor<16x16xindex>
      %69 = arith.addi %40, %68 : tensor<16x16xindex>
      %70 = tt.addptr %arg2, %69 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %70, %67 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %71 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %72 = arith.truncf %71 : tensor<16x16xf32> to tensor<16x16xf16>
      %73 = tt.splat %c67 : index -> tensor<16x16xindex>
      %74 = arith.addi %40, %73 : tensor<16x16xindex>
      %75 = tt.addptr %arg2, %74 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %75, %72 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
    }
    affine.for %arg6 = 0 to 4 {
      %24 = tt.splat %c64 : index -> tensor<16x16xindex>
      %25 = tt.splat %23 : i1 -> tensor<16x16xi1>
      %26 = affine.apply #map()[%arg6]
      %27 = tt.extract %15[%26, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %28 = arith.truncf %27 : tensor<16x16xf32> to tensor<16x16xf16>
      %29 = tt.splat %c4 : index -> tensor<16x16xindex>
      %30 = arith.muli %9, %29 : tensor<16x16xindex>
      %31 = arith.muli %1, %c128 : index
      %32 = tt.splat %31 : index -> tensor<16x16xindex>
      %33 = arith.addi %30, %32 : tensor<16x16xindex>
      %34 = arith.muli %11, %29 : tensor<16x16xindex>
      %35 = tt.splat %arg6 : index -> tensor<16x16xindex>
      %36 = arith.addi %35, %34 : tensor<16x16xindex>
      %37 = tt.splat %16 : index -> tensor<16x16xindex>
      %38 = arith.addi %36, %37 : tensor<16x16xindex>
      %39 = arith.addi %38, %24 : tensor<16x16xindex>
      %40 = tt.splat %5 : index -> tensor<16x16xindex>
      %41 = arith.muli %39, %40 : tensor<16x16xindex>
      %42 = arith.addi %33, %41 : tensor<16x16xindex>
      %43 = tt.addptr %arg2, %42 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %43, %28 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %44 = tt.extract %15[%26, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %45 = arith.truncf %44 : tensor<16x16xf32> to tensor<16x16xf16>
      %46 = tt.splat %c1 : index -> tensor<16x16xindex>
      %47 = arith.addi %42, %46 : tensor<16x16xindex>
      %48 = tt.addptr %arg2, %47 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %48, %45 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %49 = tt.extract %15[%26, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %50 = arith.truncf %49 : tensor<16x16xf32> to tensor<16x16xf16>
      %51 = tt.splat %c2 : index -> tensor<16x16xindex>
      %52 = arith.addi %42, %51 : tensor<16x16xindex>
      %53 = tt.addptr %arg2, %52 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %53, %50 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %54 = tt.extract %15[%26, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %55 = arith.truncf %54 : tensor<16x16xf32> to tensor<16x16xf16>
      %56 = tt.splat %c3 : index -> tensor<16x16xindex>
      %57 = arith.addi %42, %56 : tensor<16x16xindex>
      %58 = tt.addptr %arg2, %57 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %58, %55 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %59 = tt.extract %15[%26, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %60 = arith.truncf %59 : tensor<16x16xf32> to tensor<16x16xf16>
      %61 = arith.addi %42, %24 : tensor<16x16xindex>
      %62 = tt.addptr %arg2, %61 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %62, %60 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %63 = tt.extract %15[%26, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %64 = arith.truncf %63 : tensor<16x16xf32> to tensor<16x16xf16>
      %65 = tt.splat %c65 : index -> tensor<16x16xindex>
      %66 = arith.addi %42, %65 : tensor<16x16xindex>
      %67 = tt.addptr %arg2, %66 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %67, %64 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %68 = tt.extract %15[%26, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %69 = arith.truncf %68 : tensor<16x16xf32> to tensor<16x16xf16>
      %70 = tt.splat %c66 : index -> tensor<16x16xindex>
      %71 = arith.addi %42, %70 : tensor<16x16xindex>
      %72 = tt.addptr %arg2, %71 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %72, %69 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %73 = tt.extract %15[%26, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %74 = arith.truncf %73 : tensor<16x16xf32> to tensor<16x16xf16>
      %75 = tt.splat %c67 : index -> tensor<16x16xindex>
      %76 = arith.addi %42, %75 : tensor<16x16xindex>
      %77 = tt.addptr %arg2, %76 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %77, %74 mask %25 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
    }
    return
  }
}
