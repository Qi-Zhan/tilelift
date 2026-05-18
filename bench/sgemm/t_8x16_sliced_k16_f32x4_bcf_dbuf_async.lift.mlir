module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c127_i32 = arith.constant 127 : i32
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = arith.addi %arg4, %c255_i32 : i32
    %1 = arith.divsi %0, %c256_i32 : i32
    %2 = arith.addi %arg3, %c127_i32 : i32
    %3 = arith.divsi %2, %c128_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async} {
    %c4096 = arith.constant 4096 : index
    %c2048 = arith.constant 2048 : index
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c4_i64 = arith.constant 4 : i64
    %c256 = arith.constant 256 : index
    %c128 = arith.constant 128 : index
    %c16 = arith.constant 16 : index
    %c128_i32 = arith.constant 128 : i32
    %c256_i32 = arith.constant 256 : i32
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c-1_i32 = arith.constant -1 : i32
    %c15_i32 = arith.constant 15 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c16_i32 = arith.constant 16 : i32
    %c8_i32 = arith.constant 8 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.addi %arg5, %c15_i32 : i32
    %3 = arith.divsi %2, %c16_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = tt.make_ptr {tile.alloc_shape = array<i64: 2, 16, 128>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 2, 16, 256>, tile.alloca, tile.ptr_id = 1 : i64} : <f32>
    %7 = arith.muli %1, %c128_i32 : i32
    %8 = arith.muli %0, %c256_i32 : i32
    %9 = tt.addptr %6, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %10 = tt.addptr %5, %c2048 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %11 = tt.addptr %6, %c4096 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %12 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8, 16>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %13 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 16>, tile.alloca, tile.ptr_id = 3 : i64} : <f32>
    %14 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %15 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8>, tile.alloca, tile.ptr_id = 5 : i64} : <f32>
    %16 = tt.make_range 0 to 16 : tensor<16xindex>
    %17 = tt.expand_dims %16, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %18 = tt.broadcast %17 : tensor<16x1xindex> -> tensor<16x16xindex>
    %19 = tt.expand_dims %16, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %20 = tt.broadcast %19 : tensor<1x16xindex> -> tensor<16x16xindex>
    %21 = arith.index_cast %18 : tensor<16x16xindex> to tensor<16x16xi32>
    %22 = arith.index_cast %20 : tensor<16x16xindex> to tensor<16x16xi32>
    %23 = tt.splat %c16_i32 : i32 -> tensor<16x16xi32>
    %24 = arith.muli %22, %23 : tensor<16x16xi32>
    %25 = arith.addi %24, %21 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 8 {
      affine.for %arg7 = 0 to 16 {
        %93 = arith.muli %arg6, %c16 : index
        %94 = arith.addi %93, %arg7 : index
        %95 = tt.splat %c128 : index -> tensor<16x16xindex>
        %96 = arith.muli %20, %95 : tensor<16x16xindex>
        %97 = tt.splat %94 : index -> tensor<16x16xindex>
        %98 = arith.addi %96, %97 : tensor<16x16xindex>
        %99 = tt.splat %c2048 : index -> tensor<16x16xindex>
        %100 = arith.muli %18, %99 : tensor<16x16xindex>
        %101 = arith.addi %100, %98 : tensor<16x16xindex>
        %102 = tt.addptr %12, %101 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        %103 = tt.splat %cst : f32 -> tensor<16x16xf32>
        tt.store %102, %103 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
    }
    %26 = tt.splat %c2_i32 : i32 -> tensor<16x16xi32>
    %27 = arith.divsi %25, %26 : tensor<16x16xi32>
    %28 = arith.remsi %25, %26 : tensor<16x16xi32>
    %29 = tt.splat %c0_i32 : i32 -> tensor<16x16xi32>
    %30 = arith.cmpi eq, %28, %29 : tensor<16x16xi32>
    %31 = tt.splat %c8_i32 : i32 -> tensor<16x16xi32>
    %32 = arith.select %30, %29, %31 : tensor<16x16xi1>, tensor<16x16xi32>
    %33 = arith.index_cast %32 : tensor<16x16xi32> to tensor<16x16xindex>
    %34 = arith.divsi %25, %23 : tensor<16x16xi32>
    %35 = arith.remsi %25, %23 : tensor<16x16xi32>
    %36 = arith.muli %35, %23 : tensor<16x16xi32>
    %37 = tt.splat %7 : i32 -> tensor<16x16xi32>
    %38 = arith.addi %37, %27 : tensor<16x16xi32>
    %39 = tt.splat %8 : i32 -> tensor<16x16xi32>
    %40 = arith.addi %39, %36 : tensor<16x16xi32>
    %41 = tt.splat %arg5 : i32 -> tensor<16x16xi32>
    %42 = arith.muli %38, %41 : tensor<16x16xi32>
    %43 = arith.addi %42, %32 : tensor<16x16xi32>
    %44 = tt.splat %arg4 : i32 -> tensor<16x16xi32>
    %45 = arith.muli %34, %44 : tensor<16x16xi32>
    %46 = arith.addi %45, %40 : tensor<16x16xi32>
    %47 = arith.index_cast %34 : tensor<16x16xi32> to tensor<16x16xindex>
    %48 = tt.splat %c256 : index -> tensor<16x16xindex>
    %49 = arith.muli %47, %48 : tensor<16x16xindex>
    %50 = tt.addptr %9, %49 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    affine.for %arg6 = 0 to 16 step 4 {
      %93 = arith.index_cast %arg6 : index to i32
      %94 = tt.splat %93 : i32 -> tensor<16x16xi32>
      %95 = arith.addi %36, %94 : tensor<16x16xi32>
      %96 = arith.index_cast %95 : tensor<16x16xi32> to tensor<16x16xindex>
      %97 = tt.splat %c4 : index -> tensor<16x16xindex>
      %98 = arith.muli %96, %97 : tensor<16x16xindex>
      %99 = arith.index_cast %98 : tensor<16x16xindex> to tensor<16x16xi64>
      %100 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %101 = arith.divsi %99, %100 : tensor<16x16xi64>
      %102 = tt.addptr %50, %101 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %103 = arith.addi %46, %94 : tensor<16x16xi32>
      %104 = arith.index_cast %103 : tensor<16x16xi32> to tensor<16x16xindex>
      %105 = arith.muli %104, %97 : tensor<16x16xindex>
      %106 = arith.index_cast %105 : tensor<16x16xindex> to tensor<16x16xi64>
      %107 = arith.divsi %106, %100 : tensor<16x16xi64>
      %108 = tt.addptr %arg1, %107 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %109 = tt.load %108 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %102, %109 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %110 = tt.addptr %108, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %111 = tt.load %110 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %112 = tt.addptr %102, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %112, %111 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %113 = tt.addptr %108, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %114 = tt.load %113 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %115 = tt.addptr %102, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %115, %114 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %116 = tt.addptr %108, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %117 = tt.load %116 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %118 = tt.addptr %102, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %118, %117 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    %51 = tt.splat %c128 : index -> tensor<16x16xindex>
    %52 = arith.muli %18, %51 : tensor<16x16xindex>
    %53 = tt.addptr %15, %52 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %54 = tt.splat %c8 : index -> tensor<16x16xindex>
    %55 = arith.muli %20, %54 : tensor<16x16xindex>
    %56 = tt.addptr %53, %55 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    affine.for %arg6 = 0 to 8 step 4 {
      %93 = arith.index_cast %arg6 : index to i32
      %94 = arith.muli %arg6, %c4 : index
      %95 = arith.index_cast %94 : index to i64
      %96 = arith.divsi %95, %c4_i64 : i64
      %97 = tt.addptr %56, %96 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
      %98 = tt.splat %93 : i32 -> tensor<16x16xi32>
      %99 = arith.addi %43, %98 : tensor<16x16xi32>
      %100 = arith.index_cast %99 : tensor<16x16xi32> to tensor<16x16xindex>
      %101 = tt.splat %c4 : index -> tensor<16x16xindex>
      %102 = arith.muli %100, %101 : tensor<16x16xindex>
      %103 = arith.index_cast %102 : tensor<16x16xindex> to tensor<16x16xi64>
      %104 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %105 = arith.divsi %103, %104 : tensor<16x16xi64>
      %106 = tt.addptr %arg0, %105 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %107 = tt.load %106 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %97, %107 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %108 = tt.addptr %106, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %109 = tt.load %108 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %110 = tt.addptr %97, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %110, %109 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %111 = tt.addptr %106, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %112 = tt.load %111 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %113 = tt.addptr %97, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %113, %112 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %114 = tt.addptr %106, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %115 = tt.load %114 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %116 = tt.addptr %97, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %116, %115 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    %57 = arith.index_cast %27 : tensor<16x16xi32> to tensor<16x16xindex>
    %58 = tt.splat %c0 : index -> tensor<16x16x8xindex>
    %59 = tt.make_range 0 to 8 : tensor<8xindex>
    %60 = tt.expand_dims %59, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %61 = tt.expand_dims %60, 0 : tensor<1x8xindex> -> tensor<1x1x8xindex>
    %62 = tt.broadcast %61 : tensor<1x1x8xindex> -> tensor<16x16x8xindex>
    %63 = tt.expand_dims %33, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %64 = tt.broadcast %63 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %65 = arith.addi %62, %64 : tensor<16x16x8xindex>
    %66 = tt.expand_dims %51, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %67 = tt.broadcast %66 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %68 = arith.muli %65, %67 : tensor<16x16x8xindex>
    %69 = tt.expand_dims %57, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %70 = tt.broadcast %69 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %71 = arith.addi %68, %70 : tensor<16x16x8xindex>
    %72 = arith.addi %58, %71 : tensor<16x16x8xindex>
    %73 = tt.addptr %5, %72 : !tt.ptr<f32>, tensor<16x16x8xindex> -> tensor<16x16x8x!tt.ptr<f32>>
    %74 = tt.expand_dims %52, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %75 = tt.broadcast %74 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %76 = tt.expand_dims %55, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %77 = tt.broadcast %76 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %78 = arith.addi %77, %62 : tensor<16x16x8xindex>
    %79 = arith.addi %75, %78 : tensor<16x16x8xindex>
    %80 = tt.addptr %15, %79 : !tt.ptr<f32>, tensor<16x16x8xindex> -> tensor<16x16x8x!tt.ptr<f32>>
    %81 = tt.load %80 : tensor<16x16x8x!tt.ptr<f32>> -> tensor<16x16x8xf32>
    tt.store %73, %81 : tensor<16x16x8x!tt.ptr<f32>>, tensor<16x16x8xf32>
    affine.for %arg6 = 1 to %4 {
      %93 = arith.muli %21, %23 : tensor<16x16xi32>
      %94 = arith.muli %18, %48 : tensor<16x16xindex>
      %95 = tt.addptr %13, %94 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %96 = tt.splat %c16 : index -> tensor<16x16xindex>
      %97 = arith.muli %20, %96 : tensor<16x16xindex>
      %98 = tt.addptr %95, %97 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %99 = arith.muli %22, %31 : tensor<16x16xi32>
      %100 = tt.addptr %14, %52 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %101 = tt.addptr %100, %55 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %102 = arith.index_cast %arg6 : index to i32
      %103 = arith.addi %102, %c-1_i32 : i32
      %104 = arith.andi %103, %c1_i32 : i32
      %105 = arith.andi %102, %c1_i32 : i32
      %106 = arith.muli %102, %c16_i32 : i32
      %107 = tt.splat %106 : i32 -> tensor<16x16xi32>
      %108 = arith.addi %107, %32 : tensor<16x16xi32>
      %109 = arith.addi %42, %108 : tensor<16x16xi32>
      %110 = arith.addi %107, %34 : tensor<16x16xi32>
      %111 = arith.muli %110, %44 : tensor<16x16xi32>
      %112 = arith.addi %111, %40 : tensor<16x16xi32>
      %113 = arith.index_cast %105 : i32 to index
      %114 = arith.muli %113, %c4096 : index
      %115 = tt.addptr %6, %114 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %116 = tt.addptr %115, %49 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      affine.for %arg7 = 0 to 16 step 4 {
        %122 = arith.index_cast %arg7 : index to i32
        %123 = tt.splat %122 : i32 -> tensor<16x16xi32>
        %124 = arith.addi %36, %123 : tensor<16x16xi32>
        %125 = arith.index_cast %124 : tensor<16x16xi32> to tensor<16x16xindex>
        %126 = tt.splat %c4 : index -> tensor<16x16xindex>
        %127 = arith.muli %125, %126 : tensor<16x16xindex>
        %128 = arith.index_cast %127 : tensor<16x16xindex> to tensor<16x16xi64>
        %129 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %130 = arith.divsi %128, %129 : tensor<16x16xi64>
        %131 = tt.addptr %116, %130 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %132 = arith.addi %112, %123 : tensor<16x16xi32>
        %133 = arith.index_cast %132 : tensor<16x16xi32> to tensor<16x16xindex>
        %134 = arith.muli %133, %126 : tensor<16x16xindex>
        %135 = arith.index_cast %134 : tensor<16x16xindex> to tensor<16x16xi64>
        %136 = arith.divsi %135, %129 : tensor<16x16xi64>
        %137 = tt.addptr %arg1, %136 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %138 = tt.load %137 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %131, %138 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %139 = tt.addptr %137, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %140 = tt.load %139 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %141 = tt.addptr %131, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %141, %140 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %142 = tt.addptr %137, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %143 = tt.load %142 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %144 = tt.addptr %131, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %144, %143 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %145 = tt.addptr %137, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %146 = tt.load %145 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %147 = tt.addptr %131, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %147, %146 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
      affine.for %arg7 = 0 to 8 step 4 {
        %122 = arith.index_cast %arg7 : index to i32
        %123 = arith.muli %arg7, %c4 : index
        %124 = arith.index_cast %123 : index to i64
        %125 = arith.divsi %124, %c4_i64 : i64
        %126 = tt.addptr %56, %125 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
        %127 = tt.splat %122 : i32 -> tensor<16x16xi32>
        %128 = arith.addi %109, %127 : tensor<16x16xi32>
        %129 = arith.index_cast %128 : tensor<16x16xi32> to tensor<16x16xindex>
        %130 = tt.splat %c4 : index -> tensor<16x16xindex>
        %131 = arith.muli %129, %130 : tensor<16x16xindex>
        %132 = arith.index_cast %131 : tensor<16x16xindex> to tensor<16x16xi64>
        %133 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %134 = arith.divsi %132, %133 : tensor<16x16xi64>
        %135 = tt.addptr %arg0, %134 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %136 = tt.load %135 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %126, %136 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %137 = tt.addptr %135, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %138 = tt.load %137 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %139 = tt.addptr %126, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %139, %138 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %140 = tt.addptr %135, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %141 = tt.load %140 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %142 = tt.addptr %126, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %142, %141 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %143 = tt.addptr %135, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %144 = tt.load %143 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %145 = tt.addptr %126, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %145, %144 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
      %117 = arith.index_cast %104 : i32 to index
      %118 = arith.muli %117, %c2048 : index
      %119 = tt.addptr %5, %118 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %120 = arith.muli %117, %c4096 : index
      %121 = tt.addptr %6, %120 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      affine.for %arg7 = 0 to 16 {
        %122 = arith.muli %arg7, %c128 : index
        %123 = tt.addptr %119, %122 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        affine.for %arg8 = 0 to 8 step 4 {
          %126 = arith.index_cast %arg8 : index to i32
          %127 = arith.muli %arg8, %c4 : index
          %128 = arith.index_cast %127 : index to i64
          %129 = arith.divsi %128, %c4_i64 : i64
          %130 = tt.addptr %101, %129 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
          %131 = tt.splat %126 : i32 -> tensor<16x16xi32>
          %132 = arith.addi %99, %131 : tensor<16x16xi32>
          %133 = arith.index_cast %132 : tensor<16x16xi32> to tensor<16x16xindex>
          %134 = tt.splat %c4 : index -> tensor<16x16xindex>
          %135 = arith.muli %133, %134 : tensor<16x16xindex>
          %136 = arith.index_cast %135 : tensor<16x16xindex> to tensor<16x16xi64>
          %137 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
          %138 = arith.divsi %136, %137 : tensor<16x16xi64>
          %139 = tt.addptr %123, %138 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
          %140 = tt.load %139 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          tt.store %130, %140 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
          %141 = tt.addptr %139, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          %142 = tt.load %141 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %143 = tt.addptr %130, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          tt.store %143, %142 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
          %144 = tt.addptr %139, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          %145 = tt.load %144 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %146 = tt.addptr %130, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          tt.store %146, %145 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
          %147 = tt.addptr %139, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          %148 = tt.load %147 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %149 = tt.addptr %130, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          tt.store %149, %148 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        }
        %124 = arith.muli %arg7, %c256 : index
        %125 = tt.addptr %121, %124 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        affine.for %arg8 = 0 to 16 step 4 {
          %126 = arith.index_cast %arg8 : index to i32
          %127 = arith.muli %arg8, %c4 : index
          %128 = arith.index_cast %127 : index to i64
          %129 = arith.divsi %128, %c4_i64 : i64
          %130 = tt.addptr %98, %129 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
          %131 = tt.splat %126 : i32 -> tensor<16x16xi32>
          %132 = arith.addi %93, %131 : tensor<16x16xi32>
          %133 = arith.index_cast %132 : tensor<16x16xi32> to tensor<16x16xindex>
          %134 = tt.splat %c4 : index -> tensor<16x16xindex>
          %135 = arith.muli %133, %134 : tensor<16x16xindex>
          %136 = arith.index_cast %135 : tensor<16x16xindex> to tensor<16x16xi64>
          %137 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
          %138 = arith.divsi %136, %137 : tensor<16x16xi64>
          %139 = tt.addptr %125, %138 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
          %140 = tt.load %139 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          tt.store %130, %140 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
          %141 = tt.addptr %139, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          %142 = tt.load %141 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %143 = tt.addptr %130, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          tt.store %143, %142 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
          %144 = tt.addptr %139, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          %145 = tt.load %144 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %146 = tt.addptr %130, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          tt.store %146, %145 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
          %147 = tt.addptr %139, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          %148 = tt.load %147 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %149 = tt.addptr %130, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
          tt.store %149, %148 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        }
        affine.for %arg8 = 0 to 8 {
          affine.for %arg9 = 0 to 16 {
            %126 = tt.splat %arg8 : index -> tensor<16x16xindex>
            %127 = arith.addi %55, %126 : tensor<16x16xindex>
            %128 = arith.addi %52, %127 : tensor<16x16xindex>
            %129 = tt.addptr %14, %128 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %130 = tt.load %129 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %131 = tt.splat %arg9 : index -> tensor<16x16xindex>
            %132 = arith.addi %97, %131 : tensor<16x16xindex>
            %133 = arith.addi %94, %132 : tensor<16x16xindex>
            %134 = tt.addptr %13, %133 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %135 = tt.load %134 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %136 = arith.muli %arg8, %c16 : index
            %137 = arith.addi %136, %arg9 : index
            %138 = arith.muli %20, %51 : tensor<16x16xindex>
            %139 = tt.splat %137 : index -> tensor<16x16xindex>
            %140 = arith.addi %138, %139 : tensor<16x16xindex>
            %141 = tt.splat %c2048 : index -> tensor<16x16xindex>
            %142 = arith.muli %18, %141 : tensor<16x16xindex>
            %143 = arith.addi %142, %140 : tensor<16x16xindex>
            %144 = tt.addptr %12, %143 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %145 = tt.load %144 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %146 = arith.mulf %130, %135 : tensor<16x16xf32>
            %147 = arith.addf %146, %145 : tensor<16x16xf32>
            tt.store %144, %147 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
          }
        }
      }
      affine.for %arg7 = 0 to 8 {
        %122 = arith.index_cast %arg7 : index to i32
        %123 = tt.splat %122 : i32 -> tensor<16x16xi32>
        %124 = arith.addi %32, %123 : tensor<16x16xi32>
        %125 = arith.index_cast %124 : tensor<16x16xi32> to tensor<16x16xindex>
        %126 = tt.splat %arg7 : index -> tensor<16x16xindex>
        %127 = arith.addi %55, %126 : tensor<16x16xindex>
        %128 = arith.addi %52, %127 : tensor<16x16xindex>
        %129 = tt.addptr %15, %128 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        %130 = tt.load %129 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %131 = arith.muli %125, %51 : tensor<16x16xindex>
        %132 = arith.addi %131, %57 : tensor<16x16xindex>
        %133 = arith.muli %113, %c2048 : index
        %134 = tt.splat %133 : index -> tensor<16x16xindex>
        %135 = arith.addi %134, %132 : tensor<16x16xindex>
        %136 = tt.addptr %5, %135 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        tt.store %136, %130 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
    }
    %82 = tt.addptr %14, %52 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %83 = tt.addptr %82, %55 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %84 = arith.muli %22, %31 : tensor<16x16xi32>
    %85 = arith.muli %18, %48 : tensor<16x16xindex>
    %86 = tt.addptr %13, %85 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %87 = tt.splat %c16 : index -> tensor<16x16xindex>
    %88 = arith.muli %20, %87 : tensor<16x16xindex>
    %89 = tt.addptr %86, %88 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %90 = arith.muli %21, %23 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 16 {
      %93 = arith.muli %arg6, %c128 : index
      %94 = tt.addptr %10, %93 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      affine.for %arg7 = 0 to 8 step 4 {
        %97 = arith.index_cast %arg7 : index to i32
        %98 = arith.muli %arg7, %c4 : index
        %99 = arith.index_cast %98 : index to i64
        %100 = arith.divsi %99, %c4_i64 : i64
        %101 = tt.addptr %83, %100 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
        %102 = tt.splat %97 : i32 -> tensor<16x16xi32>
        %103 = arith.addi %84, %102 : tensor<16x16xi32>
        %104 = arith.index_cast %103 : tensor<16x16xi32> to tensor<16x16xindex>
        %105 = tt.splat %c4 : index -> tensor<16x16xindex>
        %106 = arith.muli %104, %105 : tensor<16x16xindex>
        %107 = arith.index_cast %106 : tensor<16x16xindex> to tensor<16x16xi64>
        %108 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %109 = arith.divsi %107, %108 : tensor<16x16xi64>
        %110 = tt.addptr %94, %109 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %111 = tt.load %110 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %101, %111 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %112 = tt.addptr %110, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %113 = tt.load %112 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %114 = tt.addptr %101, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %114, %113 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %115 = tt.addptr %110, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %116 = tt.load %115 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %117 = tt.addptr %101, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %117, %116 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %118 = tt.addptr %110, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %119 = tt.load %118 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %120 = tt.addptr %101, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %120, %119 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
      %95 = arith.muli %arg6, %c256 : index
      %96 = tt.addptr %11, %95 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      affine.for %arg7 = 0 to 16 step 4 {
        %97 = arith.index_cast %arg7 : index to i32
        %98 = arith.muli %arg7, %c4 : index
        %99 = arith.index_cast %98 : index to i64
        %100 = arith.divsi %99, %c4_i64 : i64
        %101 = tt.addptr %89, %100 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
        %102 = tt.splat %97 : i32 -> tensor<16x16xi32>
        %103 = arith.addi %90, %102 : tensor<16x16xi32>
        %104 = arith.index_cast %103 : tensor<16x16xi32> to tensor<16x16xindex>
        %105 = tt.splat %c4 : index -> tensor<16x16xindex>
        %106 = arith.muli %104, %105 : tensor<16x16xindex>
        %107 = arith.index_cast %106 : tensor<16x16xindex> to tensor<16x16xi64>
        %108 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %109 = arith.divsi %107, %108 : tensor<16x16xi64>
        %110 = tt.addptr %96, %109 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %111 = tt.load %110 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %101, %111 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %112 = tt.addptr %110, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %113 = tt.load %112 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %114 = tt.addptr %101, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %114, %113 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %115 = tt.addptr %110, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %116 = tt.load %115 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %117 = tt.addptr %101, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %117, %116 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %118 = tt.addptr %110, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %119 = tt.load %118 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %120 = tt.addptr %101, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %120, %119 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
      affine.for %arg7 = 0 to 8 {
        affine.for %arg8 = 0 to 16 {
          %97 = tt.splat %arg7 : index -> tensor<16x16xindex>
          %98 = arith.addi %55, %97 : tensor<16x16xindex>
          %99 = arith.addi %52, %98 : tensor<16x16xindex>
          %100 = tt.addptr %14, %99 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
          %101 = tt.load %100 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %102 = tt.splat %arg8 : index -> tensor<16x16xindex>
          %103 = arith.addi %88, %102 : tensor<16x16xindex>
          %104 = arith.addi %85, %103 : tensor<16x16xindex>
          %105 = tt.addptr %13, %104 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
          %106 = tt.load %105 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %107 = arith.muli %arg7, %c16 : index
          %108 = arith.addi %107, %arg8 : index
          %109 = arith.muli %20, %51 : tensor<16x16xindex>
          %110 = tt.splat %108 : index -> tensor<16x16xindex>
          %111 = arith.addi %109, %110 : tensor<16x16xindex>
          %112 = tt.splat %c2048 : index -> tensor<16x16xindex>
          %113 = arith.muli %18, %112 : tensor<16x16xindex>
          %114 = arith.addi %113, %111 : tensor<16x16xindex>
          %115 = tt.addptr %12, %114 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
          %116 = tt.load %115 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %117 = arith.mulf %101, %106 : tensor<16x16xf32>
          %118 = arith.addf %117, %116 : tensor<16x16xf32>
          tt.store %115, %118 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        }
      }
    }
    %91 = arith.addi %37, %84 : tensor<16x16xi32>
    %92 = arith.addi %39, %90 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 8 {
      %93 = arith.index_cast %arg6 : index to i32
      %94 = tt.splat %93 : i32 -> tensor<16x16xi32>
      %95 = arith.addi %91, %94 : tensor<16x16xi32>
      %96 = arith.muli %95, %44 : tensor<16x16xi32>
      %97 = tt.splat %c2048 : index -> tensor<16x16xindex>
      %98 = arith.muli %18, %97 : tensor<16x16xindex>
      %99 = tt.addptr %12, %98 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %100 = arith.muli %20, %51 : tensor<16x16xindex>
      %101 = tt.addptr %99, %100 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %102 = arith.muli %arg6, %c16 : index
      %103 = tt.addptr %101, %102 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      affine.for %arg7 = 0 to 16 step 4 {
        %104 = arith.index_cast %arg7 : index to i32
        %105 = tt.splat %104 : i32 -> tensor<16x16xi32>
        %106 = arith.addi %92, %105 : tensor<16x16xi32>
        %107 = arith.addi %96, %106 : tensor<16x16xi32>
        %108 = arith.index_cast %107 : tensor<16x16xi32> to tensor<16x16xindex>
        %109 = tt.splat %c4 : index -> tensor<16x16xindex>
        %110 = arith.muli %108, %109 : tensor<16x16xindex>
        %111 = arith.index_cast %110 : tensor<16x16xindex> to tensor<16x16xi64>
        %112 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %113 = arith.divsi %111, %112 : tensor<16x16xi64>
        %114 = tt.addptr %arg2, %113 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %115 = arith.muli %arg7, %c4 : index
        %116 = arith.index_cast %115 : index to i64
        %117 = arith.divsi %116, %c4_i64 : i64
        %118 = tt.addptr %103, %117 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
        %119 = tt.load %118 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %114, %119 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %120 = tt.addptr %118, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %121 = tt.load %120 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %122 = tt.addptr %114, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %122, %121 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %123 = tt.addptr %118, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %124 = tt.load %123 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %125 = tt.addptr %114, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %125, %124 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %126 = tt.addptr %118, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %127 = tt.load %126 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %128 = tt.addptr %114, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %128, %127 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
    }
    return
  }
}
