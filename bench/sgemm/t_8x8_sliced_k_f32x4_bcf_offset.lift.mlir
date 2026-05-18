#map = affine_map<()[s0] -> (s0 + 4)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c128_i32 = arith.constant 128 : i32
    %c127_i32 = arith.constant 127 : i32
    %0 = arith.addi %arg4, %c127_i32 : i32
    %1 = arith.divsi %0, %c128_i32 : i32
    %2 = arith.addi %arg3, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset} {
    %c6 = arith.constant 6 : index
    %c5 = arith.constant 5 : index
    %c4_i64 = arith.constant 4 : i64
    %c128 = arith.constant 128 : index
    %true = arith.constant true
    %c64_i32 = arith.constant 64 : i32
    %c2_i32 = arith.constant 2 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
    %c4 = arith.constant 4 : index
    %c7 = arith.constant 7 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.index_cast %1 : i32 to index
    %3 = arith.index_cast %arg3 : i32 to index
    %4 = arith.muli %1, %c128_i32 : i32
    %5 = arith.muli %0, %c128_i32 : i32
    %6 = arith.addi %4, %c64_i32 : i32
    %7 = tt.make_range 0 to 16 : tensor<16xindex>
    %8 = tt.expand_dims %7, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %9 = tt.broadcast %8 : tensor<16x1xindex> -> tensor<16x16xindex>
    %10 = tt.expand_dims %7, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %11 = tt.broadcast %10 : tensor<1x16xindex> -> tensor<16x16xindex>
    %12 = tt.splat %cst : f32 -> tensor<16x16xf32>
    %13 = tt.expand_dims %12, 2 : tensor<16x16xf32> -> tensor<16x16x1xf32>
    %14 = tt.expand_dims %13, 3 : tensor<16x16x1xf32> -> tensor<16x16x1x1xf32>
    %15 = tt.broadcast %14 : tensor<16x16x1x1xf32> -> tensor<16x16x8x8xf32>
    %16 = arith.muli %2, %c128 : index
    %17 = arith.subi %16, %3 : index
    %18 = arith.cmpi sge, %17, %c0 : index
    %19 = arith.cmpi sge, %5, %arg4 : i32
    %20 = arith.cmpi slt, %17, %c0 : index
    %21 = arith.andi %20, %19 : i1
    %22 = arith.ori %18, %21 : i1
    %23 = arith.xori %22, %true : i1
    %24 = arith.index_cast %9 : tensor<16x16xindex> to tensor<16x16xi32>
    %25 = tt.splat %c8_i32 : i32 -> tensor<16x16xi32>
    %26 = arith.muli %24, %25 : tensor<16x16xi32>
    %27 = tt.splat %c2_i32 : i32 -> tensor<16x16xi32>
    %28 = arith.divsi %26, %27 : tensor<16x16xi32>
    %29 = arith.index_cast %11 : tensor<16x16xindex> to tensor<16x16xi32>
    %30 = arith.muli %29, %25 : tensor<16x16xi32>
    %31 = arith.divsi %30, %27 : tensor<16x16xi32>
    %32 = tt.splat %4 : i32 -> tensor<16x16xi32>
    %33 = arith.addi %32, %31 : tensor<16x16xi32>
    %34 = tt.splat %5 : i32 -> tensor<16x16xi32>
    %35 = arith.addi %34, %28 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 4 {
      %38 = arith.index_cast %arg6 : index to i32
      %39 = tt.splat %38 : i32 -> tensor<16x16xi32>
      %40 = arith.addi %33, %39 : tensor<16x16xi32>
      %41 = tt.splat %arg4 : i32 -> tensor<16x16xi32>
      %42 = arith.muli %40, %41 : tensor<16x16xi32>
      %43 = arith.addi %42, %35 : tensor<16x16xi32>
      %44 = arith.index_cast %43 : tensor<16x16xi32> to tensor<16x16xindex>
      %45 = tt.splat %c4 : index -> tensor<16x16xindex>
      %46 = arith.muli %44, %45 : tensor<16x16xindex>
      %47 = arith.index_cast %46 : tensor<16x16xindex> to tensor<16x16xi64>
      %48 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %49 = arith.divsi %47, %48 : tensor<16x16xi64>
      %50 = tt.addptr %arg2, %49 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %51 = tt.splat %23 : i1 -> tensor<16x16xi1>
      %52 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      tt.store %50, %52 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %53 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %54 = tt.addptr %50, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %54, %53 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %55 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %56 = tt.addptr %50, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %56, %55 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %57 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %58 = tt.addptr %50, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %58, %57 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %59 = tt.splat %c64_i32 : i32 -> tensor<16x16xi32>
      %60 = arith.addi %43, %59 : tensor<16x16xi32>
      %61 = arith.index_cast %60 : tensor<16x16xi32> to tensor<16x16xindex>
      %62 = arith.muli %61, %45 : tensor<16x16xindex>
      %63 = arith.index_cast %62 : tensor<16x16xindex> to tensor<16x16xi64>
      %64 = arith.divsi %63, %48 : tensor<16x16xi64>
      %65 = tt.addptr %arg2, %64 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %66 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      tt.store %65, %66 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %67 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %68 = tt.addptr %65, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %68, %67 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %69 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %70 = tt.addptr %65, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %70, %69 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %71 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %72 = tt.addptr %65, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %72, %71 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    %36 = tt.splat %6 : i32 -> tensor<16x16xi32>
    %37 = arith.addi %36, %31 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 4 {
      %38 = arith.index_cast %arg6 : index to i32
      %39 = tt.splat %38 : i32 -> tensor<16x16xi32>
      %40 = arith.addi %37, %39 : tensor<16x16xi32>
      %41 = tt.splat %arg4 : i32 -> tensor<16x16xi32>
      %42 = arith.muli %40, %41 : tensor<16x16xi32>
      %43 = arith.addi %42, %35 : tensor<16x16xi32>
      %44 = arith.index_cast %43 : tensor<16x16xi32> to tensor<16x16xindex>
      %45 = tt.splat %c4 : index -> tensor<16x16xindex>
      %46 = arith.muli %44, %45 : tensor<16x16xindex>
      %47 = arith.index_cast %46 : tensor<16x16xindex> to tensor<16x16xi64>
      %48 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %49 = arith.divsi %47, %48 : tensor<16x16xi64>
      %50 = tt.addptr %arg2, %49 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %51 = tt.splat %23 : i1 -> tensor<16x16xi1>
      %52 = affine.apply #map()[%arg6]
      %53 = tt.extract %15[%52, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      tt.store %50, %53 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %54 = tt.extract %15[%52, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %55 = tt.addptr %50, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %55, %54 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %56 = tt.extract %15[%52, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %57 = tt.addptr %50, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %57, %56 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %58 = tt.extract %15[%52, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %59 = tt.addptr %50, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %59, %58 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %60 = tt.splat %c64_i32 : i32 -> tensor<16x16xi32>
      %61 = arith.addi %43, %60 : tensor<16x16xi32>
      %62 = arith.index_cast %61 : tensor<16x16xi32> to tensor<16x16xindex>
      %63 = arith.muli %62, %45 : tensor<16x16xindex>
      %64 = arith.index_cast %63 : tensor<16x16xindex> to tensor<16x16xi64>
      %65 = arith.divsi %64, %48 : tensor<16x16xi64>
      %66 = tt.addptr %arg2, %65 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %67 = tt.extract %15[%52, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      tt.store %66, %67 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %68 = tt.extract %15[%52, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %69 = tt.addptr %66, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %69, %68 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %70 = tt.extract %15[%52, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %71 = tt.addptr %66, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %71, %70 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %72 = tt.extract %15[%52, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
      %73 = tt.addptr %66, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %73, %72 mask %51 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    return
  }
}
