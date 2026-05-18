module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.endianness", "little">, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c63_i32 = arith.constant 63 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = arith.addi %arg4, %c63_i32 : i32
    %1 = arith.divsi %0, %c64_i32 : i32
    %2 = arith.addi %arg3, %c63_i32 : i32
    %3 = arith.divsi %2, %c64_i32 : i32
    %4 = arith.index_cast %1 : i32 to index
    %5 = arith.index_cast %3 : i32 to index
    affine.parallel (%arg6, %arg7) = (0, 0) to (symbol(%4), symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async} {
    %c4 = arith.constant 4 : index
    %c1024 = arith.constant 1024 : index
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c4_i64 = arith.constant 4 : i64
    %c64 = arith.constant 64 : index
    %c256 = arith.constant 256 : index
    %c32 = arith.constant 32 : index
    %c64_i32 = arith.constant 64 : i32
    %c1 = arith.constant 1 : index
    %c-1_i32 = arith.constant -1 : i32
    %c15_i32 = arith.constant 15 : i32
    %c16_i32 = arith.constant 16 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c4_i32 = arith.constant 4 : i32
    %c8_i32 = arith.constant 8 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.addi %arg5, %c15_i32 : i32
    %3 = arith.divsi %2, %c16_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = tt.make_ptr {tile.alloc_shape = array<i64: 2, 16, 64>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 2, 16, 64>, tile.alloca, tile.ptr_id = 1 : i64} : <f32>
    %7 = arith.muli %1, %c64_i32 : i32
    %8 = arith.muli %0, %c64_i32 : i32
    %9 = tt.addptr %6, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %10 = tt.addptr %5, %c1024 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %11 = tt.addptr %6, %c1024 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %12 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 8, 8, 4>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %13 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 8, 4>, tile.alloca, tile.ptr_id = 3 : i64} : <f32>
    %14 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 8, 8>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %15 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 8, 8>, tile.alloca, tile.ptr_id = 5 : i64} : <f32>
    %16 = tt.make_range 0 to 16 : tensor<16xindex>
    %17 = tt.expand_dims %16, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %18 = tt.broadcast %17 : tensor<16x1xindex> -> tensor<16x8xindex>
    %19 = tt.make_range 0 to 8 : tensor<8xindex>
    %20 = tt.expand_dims %19, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %21 = tt.broadcast %20 : tensor<1x8xindex> -> tensor<16x8xindex>
    %22 = arith.index_cast %18 : tensor<16x8xindex> to tensor<16x8xi32>
    %23 = arith.index_cast %21 : tensor<16x8xindex> to tensor<16x8xi32>
    %24 = tt.splat %c16_i32 : i32 -> tensor<16x8xi32>
    %25 = arith.muli %23, %24 : tensor<16x8xi32>
    %26 = arith.addi %25, %22 : tensor<16x8xi32>
    affine.for %arg6 = 0 to 8 {
      affine.for %arg7 = 0 to 4 {
        %113 = arith.muli %arg6, %c4 : index
        %114 = arith.addi %113, %arg7 : index
        %115 = tt.splat %c32 : index -> tensor<16x8xindex>
        %116 = arith.muli %21, %115 : tensor<16x8xindex>
        %117 = tt.splat %114 : index -> tensor<16x8xindex>
        %118 = arith.addi %116, %117 : tensor<16x8xindex>
        %119 = tt.splat %c256 : index -> tensor<16x8xindex>
        %120 = arith.muli %18, %119 : tensor<16x8xindex>
        %121 = arith.addi %120, %118 : tensor<16x8xindex>
        %122 = tt.addptr %12, %121 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
        %123 = tt.splat %cst : f32 -> tensor<16x8xf32>
        tt.store %122, %123 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      }
    }
    %27 = tt.splat %c2_i32 : i32 -> tensor<16x8xi32>
    %28 = arith.divsi %26, %27 : tensor<16x8xi32>
    %29 = arith.remsi %26, %27 : tensor<16x8xi32>
    %30 = tt.splat %c0_i32 : i32 -> tensor<16x8xi32>
    %31 = arith.cmpi eq, %29, %30 : tensor<16x8xi32>
    %32 = tt.splat %c8_i32 : i32 -> tensor<16x8xi32>
    %33 = arith.select %31, %30, %32 : tensor<16x8xi1>, tensor<16x8xi32>
    %34 = arith.index_cast %33 : tensor<16x8xi32> to tensor<16x8xindex>
    %35 = arith.divsi %26, %32 : tensor<16x8xi32>
    %36 = arith.remsi %26, %32 : tensor<16x8xi32>
    %37 = arith.muli %36, %32 : tensor<16x8xi32>
    %38 = tt.splat %7 : i32 -> tensor<16x8xi32>
    %39 = arith.addi %38, %28 : tensor<16x8xi32>
    %40 = tt.splat %8 : i32 -> tensor<16x8xi32>
    %41 = arith.addi %40, %37 : tensor<16x8xi32>
    %42 = tt.splat %arg5 : i32 -> tensor<16x8xi32>
    %43 = arith.muli %39, %42 : tensor<16x8xi32>
    %44 = arith.addi %43, %33 : tensor<16x8xi32>
    %45 = tt.splat %arg4 : i32 -> tensor<16x8xi32>
    %46 = arith.muli %35, %45 : tensor<16x8xi32>
    %47 = arith.addi %46, %41 : tensor<16x8xi32>
    %48 = arith.index_cast %35 : tensor<16x8xi32> to tensor<16x8xindex>
    %49 = tt.splat %c64 : index -> tensor<16x8xindex>
    %50 = arith.muli %48, %49 : tensor<16x8xindex>
    %51 = tt.addptr %9, %50 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
    affine.for %arg6 = 0 to 8 step 4 {
      %113 = arith.index_cast %arg6 : index to i32
      %114 = tt.splat %113 : i32 -> tensor<16x8xi32>
      %115 = arith.addi %37, %114 : tensor<16x8xi32>
      %116 = arith.index_cast %115 : tensor<16x8xi32> to tensor<16x8xindex>
      %117 = tt.splat %c4 : index -> tensor<16x8xindex>
      %118 = arith.muli %116, %117 : tensor<16x8xindex>
      %119 = arith.index_cast %118 : tensor<16x8xindex> to tensor<16x8xi64>
      %120 = tt.splat %c4_i64 : i64 -> tensor<16x8xi64>
      %121 = arith.divsi %119, %120 : tensor<16x8xi64>
      %122 = tt.addptr %51, %121 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
      %123 = arith.addi %47, %114 : tensor<16x8xi32>
      %124 = arith.index_cast %123 : tensor<16x8xi32> to tensor<16x8xindex>
      %125 = arith.muli %124, %117 : tensor<16x8xindex>
      %126 = arith.index_cast %125 : tensor<16x8xindex> to tensor<16x8xi64>
      %127 = arith.divsi %126, %120 : tensor<16x8xi64>
      %128 = tt.addptr %arg1, %127 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
      %129 = tt.load %128 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %122, %129 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %130 = tt.addptr %128, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %131 = tt.load %130 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %132 = tt.addptr %122, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %132, %131 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %133 = tt.addptr %128, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %134 = tt.load %133 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %135 = tt.addptr %122, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %135, %134 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %136 = tt.addptr %128, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %137 = tt.load %136 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %138 = tt.addptr %122, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %138, %137 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
    }
    %52 = arith.muli %18, %49 : tensor<16x8xindex>
    %53 = tt.addptr %15, %52 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
    %54 = tt.splat %c8 : index -> tensor<16x8xindex>
    %55 = arith.muli %21, %54 : tensor<16x8xindex>
    %56 = tt.addptr %53, %55 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
    affine.for %arg6 = 0 to 8 step 4 {
      %113 = arith.index_cast %arg6 : index to i32
      %114 = arith.muli %arg6, %c4 : index
      %115 = arith.index_cast %114 : index to i64
      %116 = arith.divsi %115, %c4_i64 : i64
      %117 = tt.addptr %56, %116 : tensor<16x8x!tt.ptr<f32>>, i64 -> tensor<16x8x!tt.ptr<f32>>
      %118 = tt.splat %113 : i32 -> tensor<16x8xi32>
      %119 = arith.addi %44, %118 : tensor<16x8xi32>
      %120 = arith.index_cast %119 : tensor<16x8xi32> to tensor<16x8xindex>
      %121 = tt.splat %c4 : index -> tensor<16x8xindex>
      %122 = arith.muli %120, %121 : tensor<16x8xindex>
      %123 = arith.index_cast %122 : tensor<16x8xindex> to tensor<16x8xi64>
      %124 = tt.splat %c4_i64 : i64 -> tensor<16x8xi64>
      %125 = arith.divsi %123, %124 : tensor<16x8xi64>
      %126 = tt.addptr %arg0, %125 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
      %127 = tt.load %126 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %117, %127 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %128 = tt.addptr %126, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %129 = tt.load %128 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %130 = tt.addptr %117, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %130, %129 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %131 = tt.addptr %126, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %132 = tt.load %131 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %133 = tt.addptr %117, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %133, %132 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %134 = tt.addptr %126, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %135 = tt.load %134 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %136 = tt.addptr %117, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %136, %135 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
    }
    %57 = arith.index_cast %28 : tensor<16x8xi32> to tensor<16x8xindex>
    %58 = tt.splat %c0 : index -> tensor<16x8x8xindex>
    %59 = tt.expand_dims %20, 0 : tensor<1x8xindex> -> tensor<1x1x8xindex>
    %60 = tt.broadcast %59 : tensor<1x1x8xindex> -> tensor<16x8x8xindex>
    %61 = tt.expand_dims %34, 2 : tensor<16x8xindex> -> tensor<16x8x1xindex>
    %62 = tt.broadcast %61 : tensor<16x8x1xindex> -> tensor<16x8x8xindex>
    %63 = arith.addi %60, %62 : tensor<16x8x8xindex>
    %64 = tt.expand_dims %49, 2 : tensor<16x8xindex> -> tensor<16x8x1xindex>
    %65 = tt.broadcast %64 : tensor<16x8x1xindex> -> tensor<16x8x8xindex>
    %66 = arith.muli %63, %65 : tensor<16x8x8xindex>
    %67 = tt.expand_dims %57, 2 : tensor<16x8xindex> -> tensor<16x8x1xindex>
    %68 = tt.broadcast %67 : tensor<16x8x1xindex> -> tensor<16x8x8xindex>
    %69 = arith.addi %66, %68 : tensor<16x8x8xindex>
    %70 = arith.addi %58, %69 : tensor<16x8x8xindex>
    %71 = tt.addptr %5, %70 : !tt.ptr<f32>, tensor<16x8x8xindex> -> tensor<16x8x8x!tt.ptr<f32>>
    %72 = tt.expand_dims %52, 2 : tensor<16x8xindex> -> tensor<16x8x1xindex>
    %73 = tt.broadcast %72 : tensor<16x8x1xindex> -> tensor<16x8x8xindex>
    %74 = tt.expand_dims %55, 2 : tensor<16x8xindex> -> tensor<16x8x1xindex>
    %75 = tt.broadcast %74 : tensor<16x8x1xindex> -> tensor<16x8x8xindex>
    %76 = arith.addi %75, %60 : tensor<16x8x8xindex>
    %77 = arith.addi %73, %76 : tensor<16x8x8xindex>
    %78 = tt.addptr %15, %77 : !tt.ptr<f32>, tensor<16x8x8xindex> -> tensor<16x8x8x!tt.ptr<f32>>
    %79 = tt.load %78 : tensor<16x8x8x!tt.ptr<f32>> -> tensor<16x8x8xf32>
    tt.store %71, %79 : tensor<16x8x8x!tt.ptr<f32>>, tensor<16x8x8xf32>
    affine.for %arg6 = 1 to %4 {
      %113 = tt.splat %c32 : index -> tensor<16x8xindex>
      %114 = arith.muli %18, %113 : tensor<16x8xindex>
      %115 = tt.addptr %13, %114 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      %116 = tt.splat %c4 : index -> tensor<16x8xindex>
      %117 = arith.muli %21, %116 : tensor<16x8xindex>
      %118 = tt.addptr %115, %117 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      %119 = tt.addptr %118, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %120 = tt.addptr %118, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %121 = tt.addptr %118, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %122 = tt.addptr %14, %52 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      %123 = tt.addptr %122, %55 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      %124 = tt.addptr %123, %c4 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %125 = tt.addptr %124, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %126 = tt.addptr %124, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %127 = tt.addptr %124, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %128 = tt.addptr %123, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %129 = tt.addptr %123, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %130 = tt.addptr %123, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %131 = tt.splat %c4_i32 : i32 -> tensor<16x8xi32>
      %132 = arith.muli %22, %131 : tensor<16x8xi32>
      %133 = arith.index_cast %132 : tensor<16x8xi32> to tensor<16x8xindex>
      %134 = arith.muli %133, %116 : tensor<16x8xindex>
      %135 = arith.index_cast %134 : tensor<16x8xindex> to tensor<16x8xi64>
      %136 = arith.muli %23, %32 : tensor<16x8xi32>
      %137 = arith.addi %136, %131 : tensor<16x8xi32>
      %138 = arith.index_cast %137 : tensor<16x8xi32> to tensor<16x8xindex>
      %139 = arith.muli %138, %116 : tensor<16x8xindex>
      %140 = arith.index_cast %139 : tensor<16x8xindex> to tensor<16x8xi64>
      %141 = arith.index_cast %136 : tensor<16x8xi32> to tensor<16x8xindex>
      %142 = arith.muli %141, %116 : tensor<16x8xindex>
      %143 = arith.index_cast %142 : tensor<16x8xindex> to tensor<16x8xi64>
      %144 = arith.index_cast %arg6 : index to i32
      %145 = arith.addi %144, %c-1_i32 : i32
      %146 = arith.andi %145, %c1_i32 : i32
      %147 = arith.andi %144, %c1_i32 : i32
      %148 = arith.muli %144, %c16_i32 : i32
      %149 = tt.splat %148 : i32 -> tensor<16x8xi32>
      %150 = arith.addi %149, %33 : tensor<16x8xi32>
      %151 = arith.addi %43, %150 : tensor<16x8xi32>
      %152 = arith.addi %149, %35 : tensor<16x8xi32>
      %153 = arith.muli %152, %45 : tensor<16x8xi32>
      %154 = arith.addi %153, %41 : tensor<16x8xi32>
      %155 = arith.index_cast %147 : i32 to index
      %156 = arith.muli %155, %c1024 : index
      %157 = tt.addptr %6, %156 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %158 = tt.addptr %157, %50 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      affine.for %arg7 = 0 to 8 step 4 {
        %163 = arith.index_cast %arg7 : index to i32
        %164 = tt.splat %163 : i32 -> tensor<16x8xi32>
        %165 = arith.addi %37, %164 : tensor<16x8xi32>
        %166 = arith.index_cast %165 : tensor<16x8xi32> to tensor<16x8xindex>
        %167 = arith.muli %166, %116 : tensor<16x8xindex>
        %168 = arith.index_cast %167 : tensor<16x8xindex> to tensor<16x8xi64>
        %169 = tt.splat %c4_i64 : i64 -> tensor<16x8xi64>
        %170 = arith.divsi %168, %169 : tensor<16x8xi64>
        %171 = tt.addptr %158, %170 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
        %172 = arith.addi %154, %164 : tensor<16x8xi32>
        %173 = arith.index_cast %172 : tensor<16x8xi32> to tensor<16x8xindex>
        %174 = arith.muli %173, %116 : tensor<16x8xindex>
        %175 = arith.index_cast %174 : tensor<16x8xindex> to tensor<16x8xi64>
        %176 = arith.divsi %175, %169 : tensor<16x8xi64>
        %177 = tt.addptr %arg1, %176 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
        %178 = tt.load %177 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %171, %178 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %179 = tt.addptr %177, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %180 = tt.load %179 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        %181 = tt.addptr %171, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        tt.store %181, %180 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %182 = tt.addptr %177, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %183 = tt.load %182 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        %184 = tt.addptr %171, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        tt.store %184, %183 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %185 = tt.addptr %177, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %186 = tt.load %185 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        %187 = tt.addptr %171, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        tt.store %187, %186 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      }
      affine.for %arg7 = 0 to 8 step 4 {
        %163 = arith.index_cast %arg7 : index to i32
        %164 = arith.muli %arg7, %c4 : index
        %165 = arith.index_cast %164 : index to i64
        %166 = arith.divsi %165, %c4_i64 : i64
        %167 = tt.addptr %56, %166 : tensor<16x8x!tt.ptr<f32>>, i64 -> tensor<16x8x!tt.ptr<f32>>
        %168 = tt.splat %163 : i32 -> tensor<16x8xi32>
        %169 = arith.addi %151, %168 : tensor<16x8xi32>
        %170 = arith.index_cast %169 : tensor<16x8xi32> to tensor<16x8xindex>
        %171 = arith.muli %170, %116 : tensor<16x8xindex>
        %172 = arith.index_cast %171 : tensor<16x8xindex> to tensor<16x8xi64>
        %173 = tt.splat %c4_i64 : i64 -> tensor<16x8xi64>
        %174 = arith.divsi %172, %173 : tensor<16x8xi64>
        %175 = tt.addptr %arg0, %174 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
        %176 = tt.load %175 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %167, %176 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %177 = tt.addptr %175, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %178 = tt.load %177 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        %179 = tt.addptr %167, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        tt.store %179, %178 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %180 = tt.addptr %175, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %181 = tt.load %180 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        %182 = tt.addptr %167, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        tt.store %182, %181 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %183 = tt.addptr %175, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %184 = tt.load %183 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        %185 = tt.addptr %167, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        tt.store %185, %184 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      }
      %159 = arith.index_cast %146 : i32 to index
      %160 = arith.muli %159, %c1024 : index
      %161 = tt.addptr %5, %160 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %162 = tt.addptr %6, %160 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      affine.for %arg7 = 0 to 16 {
        %163 = arith.muli %arg7, %c64 : index
        %164 = tt.addptr %161, %163 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %165 = tt.splat %c4_i64 : i64 -> tensor<16x8xi64>
        %166 = arith.divsi %143, %165 : tensor<16x8xi64>
        %167 = tt.addptr %164, %166 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
        %168 = tt.load %167 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %123, %168 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %169 = tt.addptr %167, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %170 = tt.load %169 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %130, %170 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %171 = tt.addptr %167, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %172 = tt.load %171 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %129, %172 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %173 = tt.addptr %167, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %174 = tt.load %173 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %128, %174 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %175 = arith.divsi %140, %165 : tensor<16x8xi64>
        %176 = tt.addptr %164, %175 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
        %177 = tt.load %176 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %124, %177 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %178 = tt.addptr %176, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %179 = tt.load %178 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %127, %179 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %180 = tt.addptr %176, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %181 = tt.load %180 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %126, %181 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %182 = tt.addptr %176, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %183 = tt.load %182 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %125, %183 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %184 = tt.addptr %162, %163 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %185 = arith.divsi %135, %165 : tensor<16x8xi64>
        %186 = tt.addptr %184, %185 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
        %187 = tt.load %186 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %118, %187 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %188 = tt.addptr %186, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %189 = tt.load %188 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %121, %189 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %190 = tt.addptr %186, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %191 = tt.load %190 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %120, %191 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        %192 = tt.addptr %186, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
        %193 = tt.load %192 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        tt.store %119, %193 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        affine.for %arg8 = 0 to 8 {
          affine.for %arg9 = 0 to 4 {
            %194 = tt.splat %arg8 : index -> tensor<16x8xindex>
            %195 = arith.addi %55, %194 : tensor<16x8xindex>
            %196 = arith.addi %52, %195 : tensor<16x8xindex>
            %197 = tt.addptr %14, %196 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
            %198 = tt.load %197 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
            %199 = tt.splat %arg9 : index -> tensor<16x8xindex>
            %200 = arith.addi %117, %199 : tensor<16x8xindex>
            %201 = arith.addi %114, %200 : tensor<16x8xindex>
            %202 = tt.addptr %13, %201 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
            %203 = tt.load %202 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
            %204 = arith.muli %arg8, %c4 : index
            %205 = arith.addi %204, %arg9 : index
            %206 = arith.muli %21, %113 : tensor<16x8xindex>
            %207 = tt.splat %205 : index -> tensor<16x8xindex>
            %208 = arith.addi %206, %207 : tensor<16x8xindex>
            %209 = tt.splat %c256 : index -> tensor<16x8xindex>
            %210 = arith.muli %18, %209 : tensor<16x8xindex>
            %211 = arith.addi %210, %208 : tensor<16x8xindex>
            %212 = tt.addptr %12, %211 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
            %213 = tt.load %212 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
            %214 = arith.mulf %198, %203 : tensor<16x8xf32>
            %215 = arith.addf %214, %213 : tensor<16x8xf32>
            tt.store %212, %215 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
          }
        }
      }
      affine.for %arg7 = 0 to 8 {
        %163 = arith.index_cast %arg7 : index to i32
        %164 = tt.splat %163 : i32 -> tensor<16x8xi32>
        %165 = arith.addi %33, %164 : tensor<16x8xi32>
        %166 = arith.index_cast %165 : tensor<16x8xi32> to tensor<16x8xindex>
        %167 = tt.splat %arg7 : index -> tensor<16x8xindex>
        %168 = arith.addi %55, %167 : tensor<16x8xindex>
        %169 = arith.addi %52, %168 : tensor<16x8xindex>
        %170 = tt.addptr %15, %169 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
        %171 = tt.load %170 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
        %172 = arith.muli %166, %49 : tensor<16x8xindex>
        %173 = arith.addi %172, %57 : tensor<16x8xindex>
        %174 = tt.splat %156 : index -> tensor<16x8xindex>
        %175 = arith.addi %174, %173 : tensor<16x8xindex>
        %176 = tt.addptr %5, %175 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
        tt.store %176, %171 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      }
    }
    %80 = arith.muli %23, %32 : tensor<16x8xi32>
    %81 = arith.index_cast %80 : tensor<16x8xi32> to tensor<16x8xindex>
    %82 = tt.splat %c4 : index -> tensor<16x8xindex>
    %83 = arith.muli %81, %82 : tensor<16x8xindex>
    %84 = arith.index_cast %83 : tensor<16x8xindex> to tensor<16x8xi64>
    %85 = tt.splat %c4_i32 : i32 -> tensor<16x8xi32>
    %86 = arith.addi %80, %85 : tensor<16x8xi32>
    %87 = arith.index_cast %86 : tensor<16x8xi32> to tensor<16x8xindex>
    %88 = arith.muli %87, %82 : tensor<16x8xindex>
    %89 = arith.index_cast %88 : tensor<16x8xindex> to tensor<16x8xi64>
    %90 = arith.muli %22, %85 : tensor<16x8xi32>
    %91 = arith.index_cast %90 : tensor<16x8xi32> to tensor<16x8xindex>
    %92 = arith.muli %91, %82 : tensor<16x8xindex>
    %93 = arith.index_cast %92 : tensor<16x8xindex> to tensor<16x8xi64>
    %94 = tt.addptr %14, %52 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
    %95 = tt.addptr %94, %55 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
    %96 = tt.addptr %95, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %97 = tt.addptr %95, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %98 = tt.addptr %95, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %99 = tt.addptr %95, %c4 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %100 = tt.addptr %99, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %101 = tt.addptr %99, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %102 = tt.addptr %99, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %103 = tt.splat %c32 : index -> tensor<16x8xindex>
    %104 = arith.muli %18, %103 : tensor<16x8xindex>
    %105 = tt.addptr %13, %104 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
    %106 = arith.muli %21, %82 : tensor<16x8xindex>
    %107 = tt.addptr %105, %106 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
    %108 = tt.addptr %107, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %109 = tt.addptr %107, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    %110 = tt.addptr %107, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
    affine.for %arg6 = 0 to 16 {
      %113 = arith.muli %arg6, %c64 : index
      %114 = tt.addptr %10, %113 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %115 = tt.splat %c4_i64 : i64 -> tensor<16x8xi64>
      %116 = arith.divsi %84, %115 : tensor<16x8xi64>
      %117 = tt.addptr %114, %116 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
      %118 = tt.load %117 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %95, %118 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %119 = tt.addptr %117, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %120 = tt.load %119 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %96, %120 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %121 = tt.addptr %117, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %122 = tt.load %121 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %97, %122 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %123 = tt.addptr %117, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %124 = tt.load %123 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %98, %124 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %125 = arith.divsi %89, %115 : tensor<16x8xi64>
      %126 = tt.addptr %114, %125 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
      %127 = tt.load %126 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %99, %127 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %128 = tt.addptr %126, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %129 = tt.load %128 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %100, %129 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %130 = tt.addptr %126, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %131 = tt.load %130 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %101, %131 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %132 = tt.addptr %126, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %133 = tt.load %132 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %102, %133 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %134 = tt.addptr %11, %113 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %135 = arith.divsi %93, %115 : tensor<16x8xi64>
      %136 = tt.addptr %134, %135 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
      %137 = tt.load %136 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %107, %137 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %138 = tt.addptr %136, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %139 = tt.load %138 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %108, %139 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %140 = tt.addptr %136, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %141 = tt.load %140 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %109, %141 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %142 = tt.addptr %136, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %143 = tt.load %142 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %110, %143 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      affine.for %arg7 = 0 to 8 {
        affine.for %arg8 = 0 to 4 {
          %144 = tt.splat %arg7 : index -> tensor<16x8xindex>
          %145 = arith.addi %55, %144 : tensor<16x8xindex>
          %146 = arith.addi %52, %145 : tensor<16x8xindex>
          %147 = tt.addptr %14, %146 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
          %148 = tt.load %147 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
          %149 = tt.splat %arg8 : index -> tensor<16x8xindex>
          %150 = arith.addi %106, %149 : tensor<16x8xindex>
          %151 = arith.addi %104, %150 : tensor<16x8xindex>
          %152 = tt.addptr %13, %151 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
          %153 = tt.load %152 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
          %154 = arith.muli %arg7, %c4 : index
          %155 = arith.addi %154, %arg8 : index
          %156 = arith.muli %21, %103 : tensor<16x8xindex>
          %157 = tt.splat %155 : index -> tensor<16x8xindex>
          %158 = arith.addi %156, %157 : tensor<16x8xindex>
          %159 = tt.splat %c256 : index -> tensor<16x8xindex>
          %160 = arith.muli %18, %159 : tensor<16x8xindex>
          %161 = arith.addi %160, %158 : tensor<16x8xindex>
          %162 = tt.addptr %12, %161 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
          %163 = tt.load %162 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
          %164 = arith.mulf %148, %153 : tensor<16x8xf32>
          %165 = arith.addf %164, %163 : tensor<16x8xf32>
          tt.store %162, %165 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
        }
      }
    }
    %111 = arith.addi %38, %80 : tensor<16x8xi32>
    %112 = arith.addi %40, %90 : tensor<16x8xi32>
    affine.for %arg6 = 0 to 8 {
      %113 = arith.index_cast %arg6 : index to i32
      %114 = tt.splat %113 : i32 -> tensor<16x8xi32>
      %115 = arith.addi %111, %114 : tensor<16x8xi32>
      %116 = arith.muli %115, %45 : tensor<16x8xi32>
      %117 = arith.addi %116, %112 : tensor<16x8xi32>
      %118 = arith.index_cast %117 : tensor<16x8xi32> to tensor<16x8xindex>
      %119 = arith.muli %118, %82 : tensor<16x8xindex>
      %120 = arith.index_cast %119 : tensor<16x8xindex> to tensor<16x8xi64>
      %121 = tt.splat %c4_i64 : i64 -> tensor<16x8xi64>
      %122 = arith.divsi %120, %121 : tensor<16x8xi64>
      %123 = tt.addptr %arg2, %122 : !tt.ptr<f32>, tensor<16x8xi64> -> tensor<16x8x!tt.ptr<f32>>
      %124 = tt.splat %c256 : index -> tensor<16x8xindex>
      %125 = arith.muli %18, %124 : tensor<16x8xindex>
      %126 = tt.addptr %12, %125 : !tt.ptr<f32>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      %127 = arith.muli %21, %103 : tensor<16x8xindex>
      %128 = tt.addptr %126, %127 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xindex> -> tensor<16x8x!tt.ptr<f32>>
      %129 = arith.muli %arg6, %c4 : index
      %130 = tt.addptr %128, %129 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %131 = tt.load %130 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      tt.store %123, %131 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %132 = tt.addptr %130, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %133 = tt.load %132 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %134 = tt.addptr %123, %c1 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %134, %133 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %135 = tt.addptr %130, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %136 = tt.load %135 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %137 = tt.addptr %123, %c2 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %137, %136 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
      %138 = tt.addptr %130, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      %139 = tt.load %138 : tensor<16x8x!tt.ptr<f32>> -> tensor<16x8xf32>
      %140 = tt.addptr %123, %c3 : tensor<16x8x!tt.ptr<f32>>, index -> tensor<16x8x!tt.ptr<f32>>
      tt.store %140, %139 : tensor<16x8x!tt.ptr<f32>>, tensor<16x8xf32>
    }
    return
  }
}
