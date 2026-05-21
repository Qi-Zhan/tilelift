module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c127_i32 = arith.constant 127 : i32
    %c128_i32 = arith.constant 128 : i32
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
      func.call @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 16, 16>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf} {
    %c4 = arith.constant 4 : index
    %c2048 = arith.constant 2048 : index
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c4_i64 = arith.constant 4 : i64
    %c128 = arith.constant 128 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %c1024 = arith.constant 1024 : index
    %c128_i32 = arith.constant 128 : i32
    %c1 = arith.constant 1 : index
    %c-1_i32 = arith.constant -1 : i32
    %c15_i32 = arith.constant 15 : i32
    %c64_i32 = arith.constant 64 : i32
    %c4_i32 = arith.constant 4 : i32
    %c16_i32 = arith.constant 16 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.addi %arg5, %c15_i32 : i32
    %3 = arith.divsi %2, %c16_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = tt.make_ptr {tile.alloc_shape = array<i64: 2, 16, 128>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %6 = tt.make_ptr {tile.alloc_shape = array<i64: 2, 16, 128>, tile.alloca, tile.ptr_id = 1 : i64} : <f32>
    %7 = arith.muli %1, %c128_i32 : i32
    %8 = arith.muli %0, %c128_i32 : i32
    %9 = tt.addptr %6, %c0 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %10 = tt.addptr %5, %c2048 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %11 = tt.addptr %6, %c2048 : !tt.ptr<f32>, index -> !tt.ptr<f32>
    %12 = arith.addi %7, %c64_i32 : i32
    %13 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8, 8>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %14 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8>, tile.alloca, tile.ptr_id = 3 : i64} : <f32>
    %15 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %16 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8>, tile.alloca, tile.ptr_id = 5 : i64} : <f32>
    %17 = tt.make_range 0 to 16 : tensor<16xindex>
    %18 = tt.expand_dims %17, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %19 = tt.broadcast %18 : tensor<16x1xindex> -> tensor<16x16xindex>
    %20 = tt.expand_dims %17, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %21 = tt.broadcast %20 : tensor<1x16xindex> -> tensor<16x16xindex>
    %22 = arith.index_cast %19 : tensor<16x16xindex> to tensor<16x16xi32>
    %23 = arith.index_cast %21 : tensor<16x16xindex> to tensor<16x16xi32>
    %24 = tt.splat %c16_i32 : i32 -> tensor<16x16xi32>
    %25 = arith.muli %23, %24 : tensor<16x16xi32>
    %26 = arith.addi %25, %22 : tensor<16x16xi32>
    %27 = tt.expand_dims %19, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %28 = tt.broadcast %27 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %29 = tt.expand_dims %28, 2 : tensor<16x16x8xindex> -> tensor<16x16x1x8xindex>
    %30 = tt.broadcast %29 : tensor<16x16x1x8xindex> -> tensor<16x16x8x8xindex>
    %31 = tt.splat %c1024 : index -> tensor<16x16x8x8xindex>
    %32 = arith.muli %30, %31 : tensor<16x16x8x8xindex>
    %33 = tt.expand_dims %21, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %34 = tt.broadcast %33 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %35 = tt.expand_dims %34, 2 : tensor<16x16x8xindex> -> tensor<16x16x1x8xindex>
    %36 = tt.broadcast %35 : tensor<16x16x1x8xindex> -> tensor<16x16x8x8xindex>
    %37 = tt.splat %c64 : index -> tensor<16x16x8x8xindex>
    %38 = arith.muli %36, %37 : tensor<16x16x8x8xindex>
    %39 = arith.addi %32, %38 : tensor<16x16x8x8xindex>
    %40 = tt.make_range 0 to 8 : tensor<8xindex>
    %41 = tt.expand_dims %40, 1 : tensor<8xindex> -> tensor<8x1xindex>
    %42 = tt.broadcast %41 : tensor<8x1xindex> -> tensor<8x8xindex>
    %43 = tt.expand_dims %42, 0 : tensor<8x8xindex> -> tensor<1x8x8xindex>
    %44 = tt.expand_dims %43, 0 : tensor<1x8x8xindex> -> tensor<1x1x8x8xindex>
    %45 = tt.broadcast %44 : tensor<1x1x8x8xindex> -> tensor<16x16x8x8xindex>
    %46 = arith.addi %39, %45 : tensor<16x16x8x8xindex>
    %47 = tt.expand_dims %40, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %48 = tt.expand_dims %47, 0 : tensor<1x8xindex> -> tensor<1x1x8xindex>
    %49 = tt.expand_dims %48, 0 : tensor<1x1x8xindex> -> tensor<1x1x1x8xindex>
    %50 = tt.broadcast %49 : tensor<1x1x1x8xindex> -> tensor<16x16x8x8xindex>
    %51 = tt.splat %c8 : index -> tensor<16x16x8x8xindex>
    %52 = arith.muli %50, %51 : tensor<16x16x8x8xindex>
    %53 = arith.addi %46, %52 : tensor<16x16x8x8xindex>
    %54 = tt.addptr %13, %53 : !tt.ptr<f32>, tensor<16x16x8x8xindex> -> tensor<16x16x8x8x!tt.ptr<f32>>
    %55 = tt.splat %cst : f32 -> tensor<16x16x8x8xf32>
    tt.store %54, %55 : tensor<16x16x8x8x!tt.ptr<f32>>, tensor<16x16x8x8xf32>
    %56 = tt.splat %c2_i32 : i32 -> tensor<16x16xi32>
    %57 = arith.divsi %26, %56 : tensor<16x16xi32>
    %58 = arith.remsi %26, %56 : tensor<16x16xi32>
    %59 = tt.splat %c0_i32 : i32 -> tensor<16x16xi32>
    %60 = arith.cmpi eq, %58, %59 : tensor<16x16xi32>
    %61 = tt.splat %c8_i32 : i32 -> tensor<16x16xi32>
    %62 = arith.select %60, %59, %61 : tensor<16x16xi1>, tensor<16x16xi32>
    %63 = arith.index_cast %62 : tensor<16x16xi32> to tensor<16x16xindex>
    %64 = arith.divsi %26, %24 : tensor<16x16xi32>
    %65 = arith.remsi %26, %24 : tensor<16x16xi32>
    %66 = arith.muli %65, %61 : tensor<16x16xi32>
    %67 = tt.splat %7 : i32 -> tensor<16x16xi32>
    %68 = arith.addi %67, %57 : tensor<16x16xi32>
    %69 = tt.splat %8 : i32 -> tensor<16x16xi32>
    %70 = arith.addi %69, %66 : tensor<16x16xi32>
    %71 = tt.splat %arg5 : i32 -> tensor<16x16xi32>
    %72 = arith.muli %68, %71 : tensor<16x16xi32>
    %73 = arith.addi %72, %62 : tensor<16x16xi32>
    %74 = tt.splat %arg4 : i32 -> tensor<16x16xi32>
    %75 = arith.muli %64, %74 : tensor<16x16xi32>
    %76 = arith.addi %75, %70 : tensor<16x16xi32>
    %77 = arith.index_cast %64 : tensor<16x16xi32> to tensor<16x16xindex>
    %78 = tt.splat %c128 : index -> tensor<16x16xindex>
    %79 = arith.muli %77, %78 : tensor<16x16xindex>
    %80 = tt.addptr %9, %79 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %81 = arith.muli %19, %78 : tensor<16x16xindex>
    %82 = tt.addptr %16, %81 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %83 = tt.splat %c8 : index -> tensor<16x16xindex>
    %84 = arith.muli %21, %83 : tensor<16x16xindex>
    %85 = tt.addptr %82, %84 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    affine.for %arg6 = 0 to 8 step 4 {
      %150 = arith.index_cast %arg6 : index to i32
      %151 = tt.splat %150 : i32 -> tensor<16x16xi32>
      %152 = arith.addi %66, %151 : tensor<16x16xi32>
      %153 = arith.index_cast %152 : tensor<16x16xi32> to tensor<16x16xindex>
      %154 = tt.splat %c4 : index -> tensor<16x16xindex>
      %155 = arith.muli %153, %154 : tensor<16x16xindex>
      %156 = arith.index_cast %155 : tensor<16x16xindex> to tensor<16x16xi64>
      %157 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %158 = arith.divsi %156, %157 : tensor<16x16xi64>
      %159 = tt.addptr %80, %158 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %160 = arith.addi %76, %151 : tensor<16x16xi32>
      %161 = arith.index_cast %160 : tensor<16x16xi32> to tensor<16x16xindex>
      %162 = arith.muli %161, %154 : tensor<16x16xindex>
      %163 = arith.index_cast %162 : tensor<16x16xindex> to tensor<16x16xi64>
      %164 = arith.divsi %163, %157 : tensor<16x16xi64>
      %165 = tt.addptr %arg1, %164 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %166 = tt.load %165 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %159, %166 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %167 = tt.addptr %165, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %168 = tt.load %167 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %169 = tt.addptr %159, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %169, %168 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %170 = tt.addptr %165, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %171 = tt.load %170 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %172 = tt.addptr %159, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %172, %171 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %173 = tt.addptr %165, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %174 = tt.load %173 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %175 = tt.addptr %159, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %175, %174 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %176 = arith.muli %arg6, %c4 : index
      %177 = arith.index_cast %176 : index to i64
      %178 = arith.divsi %177, %c4_i64 : i64
      %179 = tt.addptr %85, %178 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
      %180 = arith.addi %73, %151 : tensor<16x16xi32>
      %181 = arith.index_cast %180 : tensor<16x16xi32> to tensor<16x16xindex>
      %182 = arith.muli %181, %154 : tensor<16x16xindex>
      %183 = arith.index_cast %182 : tensor<16x16xindex> to tensor<16x16xi64>
      %184 = arith.divsi %183, %157 : tensor<16x16xi64>
      %185 = tt.addptr %arg0, %184 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %186 = tt.load %185 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %179, %186 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %187 = tt.addptr %185, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %188 = tt.load %187 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %189 = tt.addptr %179, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %189, %188 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %190 = tt.addptr %185, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %191 = tt.load %190 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %192 = tt.addptr %179, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %192, %191 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %193 = tt.addptr %185, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %194 = tt.load %193 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %195 = tt.addptr %179, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %195, %194 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    %86 = arith.index_cast %57 : tensor<16x16xi32> to tensor<16x16xindex>
    %87 = tt.broadcast %48 : tensor<1x1x8xindex> -> tensor<16x16x8xindex>
    %88 = tt.expand_dims %63, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %89 = tt.broadcast %88 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %90 = arith.addi %87, %89 : tensor<16x16x8xindex>
    %91 = tt.expand_dims %78, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %92 = tt.broadcast %91 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %93 = arith.muli %90, %92 : tensor<16x16x8xindex>
    %94 = tt.expand_dims %86, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %95 = tt.broadcast %94 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %96 = arith.addi %93, %95 : tensor<16x16x8xindex>
    %97 = tt.splat %c0 : index -> tensor<16x16x8xindex>
    %98 = arith.addi %96, %97 : tensor<16x16x8xindex>
    %99 = tt.addptr %5, %98 : !tt.ptr<f32>, tensor<16x16x8xindex> -> tensor<16x16x8x!tt.ptr<f32>>
    %100 = tt.expand_dims %81, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %101 = tt.broadcast %100 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %102 = tt.expand_dims %84, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %103 = tt.broadcast %102 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %104 = arith.addi %101, %103 : tensor<16x16x8xindex>
    %105 = arith.addi %104, %87 : tensor<16x16x8xindex>
    %106 = tt.addptr %16, %105 : !tt.ptr<f32>, tensor<16x16x8xindex> -> tensor<16x16x8x!tt.ptr<f32>>
    %107 = tt.load %106 : tensor<16x16x8x!tt.ptr<f32>> -> tensor<16x16x8xf32>
    tt.store %99, %107 : tensor<16x16x8x!tt.ptr<f32>>, tensor<16x16x8xf32>
    affine.for %arg6 = 1 to %4 {
      %150 = tt.addptr %14, %81 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %151 = tt.addptr %150, %84 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %152 = tt.addptr %151, %c4 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %153 = tt.addptr %152, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %154 = tt.addptr %152, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %155 = tt.addptr %152, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %156 = tt.addptr %151, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %157 = tt.addptr %151, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %158 = tt.addptr %151, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %159 = tt.addptr %15, %81 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %160 = tt.addptr %159, %84 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %161 = tt.addptr %160, %c4 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %162 = tt.addptr %161, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %163 = tt.addptr %161, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %164 = tt.addptr %161, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %165 = tt.addptr %160, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %166 = tt.addptr %160, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %167 = tt.addptr %160, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %168 = arith.muli %22, %61 : tensor<16x16xi32>
      %169 = arith.divsi %168, %56 : tensor<16x16xi32>
      %170 = tt.splat %c64_i32 : i32 -> tensor<16x16xi32>
      %171 = arith.addi %169, %170 : tensor<16x16xi32>
      %172 = arith.index_cast %171 : tensor<16x16xi32> to tensor<16x16xindex>
      %173 = tt.splat %c4 : index -> tensor<16x16xindex>
      %174 = arith.muli %172, %173 : tensor<16x16xindex>
      %175 = arith.index_cast %174 : tensor<16x16xindex> to tensor<16x16xi64>
      %176 = arith.index_cast %169 : tensor<16x16xi32> to tensor<16x16xindex>
      %177 = arith.muli %176, %173 : tensor<16x16xindex>
      %178 = arith.index_cast %177 : tensor<16x16xindex> to tensor<16x16xi64>
      %179 = arith.muli %23, %61 : tensor<16x16xi32>
      %180 = arith.divsi %179, %56 : tensor<16x16xi32>
      %181 = arith.addi %180, %170 : tensor<16x16xi32>
      %182 = arith.index_cast %181 : tensor<16x16xi32> to tensor<16x16xindex>
      %183 = arith.muli %182, %173 : tensor<16x16xindex>
      %184 = arith.index_cast %183 : tensor<16x16xindex> to tensor<16x16xi64>
      %185 = arith.index_cast %180 : tensor<16x16xi32> to tensor<16x16xindex>
      %186 = arith.muli %185, %173 : tensor<16x16xindex>
      %187 = arith.index_cast %186 : tensor<16x16xindex> to tensor<16x16xi64>
      %188 = arith.index_cast %arg6 : index to i32
      %189 = arith.addi %188, %c-1_i32 : i32
      %190 = arith.andi %189, %c1_i32 : i32
      %191 = arith.andi %188, %c1_i32 : i32
      %192 = arith.muli %188, %c16_i32 : i32
      %193 = tt.splat %192 : i32 -> tensor<16x16xi32>
      %194 = arith.addi %193, %62 : tensor<16x16xi32>
      %195 = arith.addi %72, %194 : tensor<16x16xi32>
      %196 = arith.addi %193, %64 : tensor<16x16xi32>
      %197 = arith.muli %196, %74 : tensor<16x16xi32>
      %198 = arith.addi %197, %70 : tensor<16x16xi32>
      %199 = arith.index_cast %191 : i32 to index
      %200 = arith.muli %199, %c2048 : index
      %201 = tt.addptr %6, %200 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %202 = tt.addptr %201, %79 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      affine.for %arg7 = 0 to 8 step 4 {
        %218 = arith.index_cast %arg7 : index to i32
        %219 = tt.splat %218 : i32 -> tensor<16x16xi32>
        %220 = arith.addi %66, %219 : tensor<16x16xi32>
        %221 = arith.index_cast %220 : tensor<16x16xi32> to tensor<16x16xindex>
        %222 = arith.muli %221, %173 : tensor<16x16xindex>
        %223 = arith.index_cast %222 : tensor<16x16xindex> to tensor<16x16xi64>
        %224 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %225 = arith.divsi %223, %224 : tensor<16x16xi64>
        %226 = tt.addptr %202, %225 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %227 = arith.addi %198, %219 : tensor<16x16xi32>
        %228 = arith.index_cast %227 : tensor<16x16xi32> to tensor<16x16xindex>
        %229 = arith.muli %228, %173 : tensor<16x16xindex>
        %230 = arith.index_cast %229 : tensor<16x16xindex> to tensor<16x16xi64>
        %231 = arith.divsi %230, %224 : tensor<16x16xi64>
        %232 = tt.addptr %arg1, %231 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %233 = tt.load %232 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %226, %233 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %234 = tt.addptr %232, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %235 = tt.load %234 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %236 = tt.addptr %226, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %236, %235 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %237 = tt.addptr %232, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %238 = tt.load %237 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %239 = tt.addptr %226, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %239, %238 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %240 = tt.addptr %232, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %241 = tt.load %240 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %242 = tt.addptr %226, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %242, %241 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %243 = arith.muli %arg7, %c4 : index
        %244 = arith.index_cast %243 : index to i64
        %245 = arith.divsi %244, %c4_i64 : i64
        %246 = tt.addptr %85, %245 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
        %247 = arith.addi %195, %219 : tensor<16x16xi32>
        %248 = arith.index_cast %247 : tensor<16x16xi32> to tensor<16x16xindex>
        %249 = arith.muli %248, %173 : tensor<16x16xindex>
        %250 = arith.index_cast %249 : tensor<16x16xindex> to tensor<16x16xi64>
        %251 = arith.divsi %250, %224 : tensor<16x16xi64>
        %252 = tt.addptr %arg0, %251 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %253 = tt.load %252 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %246, %253 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %254 = tt.addptr %252, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %255 = tt.load %254 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %256 = tt.addptr %246, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %256, %255 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %257 = tt.addptr %252, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %258 = tt.load %257 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %259 = tt.addptr %246, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %259, %258 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %260 = tt.addptr %252, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %261 = tt.load %260 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %262 = tt.addptr %246, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %262, %261 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
      %203 = arith.index_cast %190 : i32 to index
      %204 = arith.muli %203, %c2048 : index
      %205 = tt.addptr %5, %204 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %206 = tt.addptr %6, %204 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      affine.for %arg7 = 0 to 16 {
        %218 = arith.muli %arg7, %c128 : index
        %219 = tt.addptr %205, %218 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %220 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %221 = arith.divsi %187, %220 : tensor<16x16xi64>
        %222 = tt.addptr %219, %221 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %223 = tt.load %222 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %160, %223 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %224 = tt.addptr %222, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %225 = tt.load %224 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %167, %225 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %226 = tt.addptr %222, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %227 = tt.load %226 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %166, %227 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %228 = tt.addptr %222, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %229 = tt.load %228 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %165, %229 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %230 = arith.divsi %184, %220 : tensor<16x16xi64>
        %231 = tt.addptr %219, %230 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %232 = tt.load %231 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %161, %232 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %233 = tt.addptr %231, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %234 = tt.load %233 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %164, %234 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %235 = tt.addptr %231, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %236 = tt.load %235 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %163, %236 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %237 = tt.addptr %231, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %238 = tt.load %237 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %162, %238 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %239 = tt.addptr %206, %218 : !tt.ptr<f32>, index -> !tt.ptr<f32>
        %240 = arith.divsi %178, %220 : tensor<16x16xi64>
        %241 = tt.addptr %239, %240 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %242 = tt.load %241 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %151, %242 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %243 = tt.addptr %241, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %244 = tt.load %243 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %158, %244 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %245 = tt.addptr %241, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %246 = tt.load %245 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %157, %246 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %247 = tt.addptr %241, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %248 = tt.load %247 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %156, %248 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %249 = arith.divsi %175, %220 : tensor<16x16xi64>
        %250 = tt.addptr %239, %249 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %251 = tt.load %250 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %152, %251 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %252 = tt.addptr %250, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %253 = tt.load %252 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %155, %253 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %254 = tt.addptr %250, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %255 = tt.load %254 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %154, %255 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %256 = tt.addptr %250, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %257 = tt.load %256 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %153, %257 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %258 = tt.expand_dims %18, 2 : tensor<16x1xindex> -> tensor<16x1x1xindex>
        %259 = tt.expand_dims %258, 3 : tensor<16x1x1xindex> -> tensor<16x1x1x1xindex>
        %260 = tt.broadcast %259 : tensor<16x1x1x1xindex> -> tensor<16x16x8x1xindex>
        %261 = tt.splat %c128 : index -> tensor<16x16x8x1xindex>
        %262 = arith.muli %260, %261 : tensor<16x16x8x1xindex>
        %263 = tt.expand_dims %20, 2 : tensor<1x16xindex> -> tensor<1x16x1xindex>
        %264 = tt.expand_dims %263, 3 : tensor<1x16x1xindex> -> tensor<1x16x1x1xindex>
        %265 = tt.broadcast %264 : tensor<1x16x1x1xindex> -> tensor<16x16x8x1xindex>
        %266 = tt.splat %c8 : index -> tensor<16x16x8x1xindex>
        %267 = arith.muli %265, %266 : tensor<16x16x8x1xindex>
        %268 = arith.addi %262, %267 : tensor<16x16x8x1xindex>
        %269 = tt.expand_dims %47, 1 : tensor<1x8xindex> -> tensor<1x1x8xindex>
        %270 = tt.expand_dims %269, 3 : tensor<1x1x8xindex> -> tensor<1x1x8x1xindex>
        %271 = tt.broadcast %270 : tensor<1x1x8x1xindex> -> tensor<16x16x8x1xindex>
        %272 = arith.addi %268, %271 : tensor<16x16x8x1xindex>
        %273 = tt.addptr %15, %272 : !tt.ptr<f32>, tensor<16x16x8x1xindex> -> tensor<16x16x8x1x!tt.ptr<f32>>
        %274 = tt.load %273 : tensor<16x16x8x1x!tt.ptr<f32>> -> tensor<16x16x8x1xf32>
        %275 = tt.broadcast %259 : tensor<16x1x1x1xindex> -> tensor<16x16x1x8xindex>
        %276 = tt.splat %c128 : index -> tensor<16x16x1x8xindex>
        %277 = arith.muli %275, %276 : tensor<16x16x1x8xindex>
        %278 = tt.broadcast %264 : tensor<1x16x1x1xindex> -> tensor<16x16x1x8xindex>
        %279 = tt.splat %c8 : index -> tensor<16x16x1x8xindex>
        %280 = arith.muli %278, %279 : tensor<16x16x1x8xindex>
        %281 = arith.addi %277, %280 : tensor<16x16x1x8xindex>
        %282 = tt.expand_dims %269, 2 : tensor<1x1x8xindex> -> tensor<1x1x1x8xindex>
        %283 = tt.broadcast %282 : tensor<1x1x1x8xindex> -> tensor<16x16x1x8xindex>
        %284 = arith.addi %281, %283 : tensor<16x16x1x8xindex>
        %285 = tt.addptr %14, %284 : !tt.ptr<f32>, tensor<16x16x1x8xindex> -> tensor<16x16x1x8x!tt.ptr<f32>>
        %286 = tt.load %285 : tensor<16x16x1x8x!tt.ptr<f32>> -> tensor<16x16x1x8xf32>
        %287 = tt.broadcast %259 : tensor<16x1x1x1xindex> -> tensor<16x16x8x8xindex>
        %288 = arith.muli %287, %31 : tensor<16x16x8x8xindex>
        %289 = tt.broadcast %264 : tensor<1x16x1x1xindex> -> tensor<16x16x8x8xindex>
        %290 = arith.muli %289, %37 : tensor<16x16x8x8xindex>
        %291 = arith.addi %288, %290 : tensor<16x16x8x8xindex>
        %292 = tt.broadcast %270 : tensor<1x1x8x1xindex> -> tensor<16x16x8x8xindex>
        %293 = arith.muli %292, %51 : tensor<16x16x8x8xindex>
        %294 = arith.addi %291, %293 : tensor<16x16x8x8xindex>
        %295 = tt.broadcast %282 : tensor<1x1x1x8xindex> -> tensor<16x16x8x8xindex>
        %296 = arith.addi %294, %295 : tensor<16x16x8x8xindex>
        %297 = tt.addptr %13, %296 : !tt.ptr<f32>, tensor<16x16x8x8xindex> -> tensor<16x16x8x8x!tt.ptr<f32>>
        %298 = tt.load %297 : tensor<16x16x8x8x!tt.ptr<f32>> -> tensor<16x16x8x8xf32>
        %299 = tt.dot %274, %286, %298 : tensor<16x16x8x1xf32>, tensor<16x16x1x8xf32>, tensor<16x16x8x8xf32> -> tensor<16x16x8x8xf32>
        tt.store %297, %299 : tensor<16x16x8x8x!tt.ptr<f32>>, tensor<16x16x8x8xf32>
      }
      %207 = tt.expand_dims %62, 2 : tensor<16x16xi32> -> tensor<16x16x1xi32>
      %208 = tt.broadcast %207 : tensor<16x16x1xi32> -> tensor<16x16x8xi32>
      %209 = arith.index_cast %87 : tensor<16x16x8xindex> to tensor<16x16x8xi32>
      %210 = arith.addi %208, %209 : tensor<16x16x8xi32>
      %211 = arith.index_cast %210 : tensor<16x16x8xi32> to tensor<16x16x8xindex>
      %212 = arith.muli %211, %92 : tensor<16x16x8xindex>
      %213 = arith.addi %212, %95 : tensor<16x16x8xindex>
      %214 = tt.splat %200 : index -> tensor<16x16x8xindex>
      %215 = arith.addi %213, %214 : tensor<16x16x8xindex>
      %216 = tt.addptr %5, %215 : !tt.ptr<f32>, tensor<16x16x8xindex> -> tensor<16x16x8x!tt.ptr<f32>>
      %217 = tt.load %106 : tensor<16x16x8x!tt.ptr<f32>> -> tensor<16x16x8xf32>
      tt.store %216, %217 : tensor<16x16x8x!tt.ptr<f32>>, tensor<16x16x8xf32>
    }
    %108 = arith.muli %23, %61 : tensor<16x16xi32>
    %109 = arith.divsi %108, %56 : tensor<16x16xi32>
    %110 = arith.index_cast %109 : tensor<16x16xi32> to tensor<16x16xindex>
    %111 = tt.splat %c4 : index -> tensor<16x16xindex>
    %112 = arith.muli %110, %111 : tensor<16x16xindex>
    %113 = arith.index_cast %112 : tensor<16x16xindex> to tensor<16x16xi64>
    %114 = tt.splat %c64_i32 : i32 -> tensor<16x16xi32>
    %115 = arith.addi %109, %114 : tensor<16x16xi32>
    %116 = arith.index_cast %115 : tensor<16x16xi32> to tensor<16x16xindex>
    %117 = arith.muli %116, %111 : tensor<16x16xindex>
    %118 = arith.index_cast %117 : tensor<16x16xindex> to tensor<16x16xi64>
    %119 = arith.muli %22, %61 : tensor<16x16xi32>
    %120 = arith.divsi %119, %56 : tensor<16x16xi32>
    %121 = arith.index_cast %120 : tensor<16x16xi32> to tensor<16x16xindex>
    %122 = arith.muli %121, %111 : tensor<16x16xindex>
    %123 = arith.index_cast %122 : tensor<16x16xindex> to tensor<16x16xi64>
    %124 = arith.addi %120, %114 : tensor<16x16xi32>
    %125 = arith.index_cast %124 : tensor<16x16xi32> to tensor<16x16xindex>
    %126 = arith.muli %125, %111 : tensor<16x16xindex>
    %127 = arith.index_cast %126 : tensor<16x16xindex> to tensor<16x16xi64>
    %128 = tt.addptr %15, %81 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %129 = tt.addptr %128, %84 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %130 = tt.addptr %129, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %131 = tt.addptr %129, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %132 = tt.addptr %129, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %133 = tt.addptr %129, %c4 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %134 = tt.addptr %133, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %135 = tt.addptr %133, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %136 = tt.addptr %133, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %137 = tt.addptr %14, %81 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %138 = tt.addptr %137, %84 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
    %139 = tt.addptr %138, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %140 = tt.addptr %138, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %141 = tt.addptr %138, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %142 = tt.addptr %138, %c4 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %143 = tt.addptr %142, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %144 = tt.addptr %142, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    %145 = tt.addptr %142, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
    affine.for %arg6 = 0 to 16 {
      %150 = arith.muli %arg6, %c128 : index
      %151 = tt.addptr %10, %150 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %152 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %153 = arith.divsi %113, %152 : tensor<16x16xi64>
      %154 = tt.addptr %151, %153 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %155 = tt.load %154 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %129, %155 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %156 = tt.addptr %154, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %157 = tt.load %156 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %130, %157 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %158 = tt.addptr %154, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %159 = tt.load %158 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %131, %159 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %160 = tt.addptr %154, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %161 = tt.load %160 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %132, %161 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %162 = arith.divsi %118, %152 : tensor<16x16xi64>
      %163 = tt.addptr %151, %162 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %164 = tt.load %163 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %133, %164 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %165 = tt.addptr %163, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %166 = tt.load %165 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %134, %166 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %167 = tt.addptr %163, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %168 = tt.load %167 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %135, %168 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %169 = tt.addptr %163, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %170 = tt.load %169 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %136, %170 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %171 = tt.addptr %11, %150 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %172 = arith.divsi %123, %152 : tensor<16x16xi64>
      %173 = tt.addptr %171, %172 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %174 = tt.load %173 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %138, %174 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %175 = tt.addptr %173, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %176 = tt.load %175 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %139, %176 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %177 = tt.addptr %173, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %178 = tt.load %177 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %140, %178 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %179 = tt.addptr %173, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %180 = tt.load %179 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %141, %180 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %181 = arith.divsi %127, %152 : tensor<16x16xi64>
      %182 = tt.addptr %171, %181 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %183 = tt.load %182 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %142, %183 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %184 = tt.addptr %182, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %185 = tt.load %184 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %143, %185 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %186 = tt.addptr %182, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %187 = tt.load %186 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %144, %187 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %188 = tt.addptr %182, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %189 = tt.load %188 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %145, %189 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %190 = tt.expand_dims %18, 2 : tensor<16x1xindex> -> tensor<16x1x1xindex>
      %191 = tt.expand_dims %190, 3 : tensor<16x1x1xindex> -> tensor<16x1x1x1xindex>
      %192 = tt.broadcast %191 : tensor<16x1x1x1xindex> -> tensor<16x16x8x1xindex>
      %193 = tt.splat %c128 : index -> tensor<16x16x8x1xindex>
      %194 = arith.muli %192, %193 : tensor<16x16x8x1xindex>
      %195 = tt.expand_dims %20, 2 : tensor<1x16xindex> -> tensor<1x16x1xindex>
      %196 = tt.expand_dims %195, 3 : tensor<1x16x1xindex> -> tensor<1x16x1x1xindex>
      %197 = tt.broadcast %196 : tensor<1x16x1x1xindex> -> tensor<16x16x8x1xindex>
      %198 = tt.splat %c8 : index -> tensor<16x16x8x1xindex>
      %199 = arith.muli %197, %198 : tensor<16x16x8x1xindex>
      %200 = arith.addi %194, %199 : tensor<16x16x8x1xindex>
      %201 = tt.expand_dims %47, 1 : tensor<1x8xindex> -> tensor<1x1x8xindex>
      %202 = tt.expand_dims %201, 3 : tensor<1x1x8xindex> -> tensor<1x1x8x1xindex>
      %203 = tt.broadcast %202 : tensor<1x1x8x1xindex> -> tensor<16x16x8x1xindex>
      %204 = arith.addi %200, %203 : tensor<16x16x8x1xindex>
      %205 = tt.addptr %15, %204 : !tt.ptr<f32>, tensor<16x16x8x1xindex> -> tensor<16x16x8x1x!tt.ptr<f32>>
      %206 = tt.load %205 : tensor<16x16x8x1x!tt.ptr<f32>> -> tensor<16x16x8x1xf32>
      %207 = tt.broadcast %191 : tensor<16x1x1x1xindex> -> tensor<16x16x1x8xindex>
      %208 = tt.splat %c128 : index -> tensor<16x16x1x8xindex>
      %209 = arith.muli %207, %208 : tensor<16x16x1x8xindex>
      %210 = tt.broadcast %196 : tensor<1x16x1x1xindex> -> tensor<16x16x1x8xindex>
      %211 = tt.splat %c8 : index -> tensor<16x16x1x8xindex>
      %212 = arith.muli %210, %211 : tensor<16x16x1x8xindex>
      %213 = arith.addi %209, %212 : tensor<16x16x1x8xindex>
      %214 = tt.expand_dims %201, 2 : tensor<1x1x8xindex> -> tensor<1x1x1x8xindex>
      %215 = tt.broadcast %214 : tensor<1x1x1x8xindex> -> tensor<16x16x1x8xindex>
      %216 = arith.addi %213, %215 : tensor<16x16x1x8xindex>
      %217 = tt.addptr %14, %216 : !tt.ptr<f32>, tensor<16x16x1x8xindex> -> tensor<16x16x1x8x!tt.ptr<f32>>
      %218 = tt.load %217 : tensor<16x16x1x8x!tt.ptr<f32>> -> tensor<16x16x1x8xf32>
      %219 = tt.broadcast %191 : tensor<16x1x1x1xindex> -> tensor<16x16x8x8xindex>
      %220 = arith.muli %219, %31 : tensor<16x16x8x8xindex>
      %221 = tt.broadcast %196 : tensor<1x16x1x1xindex> -> tensor<16x16x8x8xindex>
      %222 = arith.muli %221, %37 : tensor<16x16x8x8xindex>
      %223 = arith.addi %220, %222 : tensor<16x16x8x8xindex>
      %224 = tt.broadcast %202 : tensor<1x1x8x1xindex> -> tensor<16x16x8x8xindex>
      %225 = arith.muli %224, %51 : tensor<16x16x8x8xindex>
      %226 = arith.addi %223, %225 : tensor<16x16x8x8xindex>
      %227 = tt.broadcast %214 : tensor<1x1x1x8xindex> -> tensor<16x16x8x8xindex>
      %228 = arith.addi %226, %227 : tensor<16x16x8x8xindex>
      %229 = tt.addptr %13, %228 : !tt.ptr<f32>, tensor<16x16x8x8xindex> -> tensor<16x16x8x8x!tt.ptr<f32>>
      %230 = tt.load %229 : tensor<16x16x8x8x!tt.ptr<f32>> -> tensor<16x16x8x8xf32>
      %231 = tt.dot %206, %218, %230 : tensor<16x16x8x1xf32>, tensor<16x16x1x8xf32>, tensor<16x16x8x8xf32> -> tensor<16x16x8x8xf32>
      tt.store %229, %231 : tensor<16x16x8x8x!tt.ptr<f32>>, tensor<16x16x8x8xf32>
    }
    %146 = arith.addi %67, %109 : tensor<16x16xi32>
    %147 = arith.addi %69, %120 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 4 {
      %150 = arith.index_cast %arg6 : index to i32
      %151 = tt.splat %150 : i32 -> tensor<16x16xi32>
      %152 = arith.addi %146, %151 : tensor<16x16xi32>
      %153 = arith.muli %152, %74 : tensor<16x16xi32>
      %154 = arith.addi %153, %147 : tensor<16x16xi32>
      %155 = arith.index_cast %154 : tensor<16x16xi32> to tensor<16x16xindex>
      %156 = arith.muli %155, %111 : tensor<16x16xindex>
      %157 = arith.index_cast %156 : tensor<16x16xindex> to tensor<16x16xi64>
      %158 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %159 = arith.divsi %157, %158 : tensor<16x16xi64>
      %160 = tt.addptr %arg2, %159 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %161 = tt.splat %c1024 : index -> tensor<16x16xindex>
      %162 = arith.muli %19, %161 : tensor<16x16xindex>
      %163 = tt.addptr %13, %162 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %164 = tt.splat %c64 : index -> tensor<16x16xindex>
      %165 = arith.muli %21, %164 : tensor<16x16xindex>
      %166 = tt.addptr %163, %165 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %167 = arith.muli %arg6, %c8 : index
      %168 = tt.addptr %166, %167 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %169 = tt.load %168 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %160, %169 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %170 = tt.addptr %168, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %171 = tt.load %170 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %172 = tt.addptr %160, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %172, %171 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %173 = tt.addptr %168, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %174 = tt.load %173 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %175 = tt.addptr %160, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %175, %174 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %176 = tt.addptr %168, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %177 = tt.load %176 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %178 = tt.addptr %160, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %178, %177 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %179 = arith.addi %154, %114 : tensor<16x16xi32>
      %180 = arith.index_cast %179 : tensor<16x16xi32> to tensor<16x16xindex>
      %181 = arith.muli %180, %111 : tensor<16x16xindex>
      %182 = arith.index_cast %181 : tensor<16x16xindex> to tensor<16x16xi64>
      %183 = arith.divsi %182, %158 : tensor<16x16xi64>
      %184 = tt.addptr %arg2, %183 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %185 = tt.addptr %168, %c4 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %186 = tt.load %185 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %184, %186 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %187 = tt.addptr %185, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %188 = tt.load %187 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %189 = tt.addptr %184, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %189, %188 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %190 = tt.addptr %185, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %191 = tt.load %190 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %192 = tt.addptr %184, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %192, %191 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %193 = tt.addptr %185, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %194 = tt.load %193 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %195 = tt.addptr %184, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %195, %194 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    %148 = tt.splat %12 : i32 -> tensor<16x16xi32>
    %149 = arith.addi %148, %109 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 4 {
      %150 = arith.index_cast %arg6 : index to i32
      %151 = tt.splat %150 : i32 -> tensor<16x16xi32>
      %152 = arith.addi %149, %151 : tensor<16x16xi32>
      %153 = arith.muli %152, %74 : tensor<16x16xi32>
      %154 = arith.addi %153, %147 : tensor<16x16xi32>
      %155 = arith.index_cast %154 : tensor<16x16xi32> to tensor<16x16xindex>
      %156 = arith.muli %155, %111 : tensor<16x16xindex>
      %157 = arith.index_cast %156 : tensor<16x16xindex> to tensor<16x16xi64>
      %158 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %159 = arith.divsi %157, %158 : tensor<16x16xi64>
      %160 = tt.addptr %arg2, %159 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %161 = arith.addi %150, %c4_i32 : i32
      %162 = arith.index_cast %161 : i32 to index
      %163 = tt.splat %c1024 : index -> tensor<16x16xindex>
      %164 = arith.muli %19, %163 : tensor<16x16xindex>
      %165 = tt.addptr %13, %164 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %166 = tt.splat %c64 : index -> tensor<16x16xindex>
      %167 = arith.muli %21, %166 : tensor<16x16xindex>
      %168 = tt.addptr %165, %167 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %169 = arith.muli %162, %c8 : index
      %170 = tt.addptr %168, %169 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %171 = tt.load %170 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %160, %171 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %172 = tt.addptr %170, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %173 = tt.load %172 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %174 = tt.addptr %160, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %174, %173 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %175 = tt.addptr %170, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %176 = tt.load %175 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %177 = tt.addptr %160, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %177, %176 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %178 = tt.addptr %170, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %179 = tt.load %178 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %180 = tt.addptr %160, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %180, %179 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %181 = arith.addi %154, %114 : tensor<16x16xi32>
      %182 = arith.index_cast %181 : tensor<16x16xi32> to tensor<16x16xindex>
      %183 = arith.muli %182, %111 : tensor<16x16xindex>
      %184 = arith.index_cast %183 : tensor<16x16xindex> to tensor<16x16xi64>
      %185 = arith.divsi %184, %158 : tensor<16x16xi64>
      %186 = tt.addptr %arg2, %185 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %187 = tt.addptr %170, %c4 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %188 = tt.load %187 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %186, %188 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %189 = tt.addptr %187, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %190 = tt.load %189 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %191 = tt.addptr %186, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %191, %190 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %192 = tt.addptr %187, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %193 = tt.load %192 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %194 = tt.addptr %186, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %194, %193 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %195 = tt.addptr %187, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %196 = tt.load %195 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      %197 = tt.addptr %186, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      tt.store %197, %196 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
    }
    return
  }
}
