#map = affine_map<()[s0, s1] -> ((s0 * 8 + s1 + 1) floordiv 8)>
#map1 = affine_map<()[s0, s1] -> (s0 * 8 + s1 - ((s0 * 8 + s1 + 1) floordiv 8) * 8 + 1)>
#map2 = affine_map<()[s0, s1] -> ((s0 * 8 + s1 + 2) floordiv 8)>
#map3 = affine_map<()[s0, s1] -> (s0 * 8 + s1 - ((s0 * 8 + s1 + 2) floordiv 8) * 8 + 2)>
#map4 = affine_map<()[s0, s1] -> ((s0 * 8 + s1 + 3) floordiv 8)>
#map5 = affine_map<()[s0, s1] -> (s0 * 8 + s1 - ((s0 * 8 + s1 + 3) floordiv 8) * 8 + 3)>
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_sgemm_t_8x8_sliced_k_f32x4(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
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
      func.call @launch_sgemm_t_8x8_sliced_k_f32x4_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_sgemm_t_8x8_sliced_k_f32x4_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_sgemm_t_8x8_sliced_k_f32x4} {
    %c-8 = arith.constant -8 : index
    %c-128 = arith.constant -128 : index
    %c-64 = arith.constant -64 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4_i64 = arith.constant 4 : i64
    %c128 = arith.constant 128 : index
    %c64 = arith.constant 64 : index
    %c8 = arith.constant 8 : index
    %c128_i32 = arith.constant 128 : i32
    %c7_i32 = arith.constant 7 : i32
    %c4 = arith.constant 4 : index
    %cst = arith.constant 0.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
    %c4_i32 = arith.constant 4 : i32
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c16_i32 = arith.constant 16 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.addi %arg5, %c7_i32 : i32
    %3 = arith.divsi %2, %c8_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = tt.make_ptr {tile.alloc_shape = array<i64: 128, 8>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %6 = arith.muli %1, %c128_i32 : i32
    %7 = arith.muli %0, %c128_i32 : i32
    %8 = tt.make_range 0 to 16 : tensor<16xindex>
    %9 = tt.expand_dims %8, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %10 = tt.broadcast %9 : tensor<16x1xindex> -> tensor<16x16xindex>
    %11 = tt.expand_dims %8, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %12 = tt.broadcast %11 : tensor<1x16xindex> -> tensor<16x16xindex>
    %13 = tt.splat %cst : f32 -> tensor<16x16xf32>
    %14 = tt.expand_dims %13, 2 : tensor<16x16xf32> -> tensor<16x16x1xf32>
    %15 = tt.expand_dims %14, 3 : tensor<16x16x1xf32> -> tensor<16x16x1x1xf32>
    %16 = tt.broadcast %15 : tensor<16x16x1x1xf32> -> tensor<16x16x8x8xf32>
    %17 = affine.for %arg6 = 0 to %4 iter_args(%arg7 = %16) -> (tensor<16x16x8x8xf32>) {
      %27 = arith.index_cast %12 : tensor<16x16xindex> to tensor<16x16xi32>
      %28 = tt.splat %c16_i32 : i32 -> tensor<16x16xi32>
      %29 = arith.muli %27, %28 : tensor<16x16xi32>
      %30 = arith.index_cast %10 : tensor<16x16xindex> to tensor<16x16xi32>
      %31 = arith.addi %29, %30 : tensor<16x16xi32>
      %32 = tt.splat %c4_i32 : i32 -> tensor<16x16xi32>
      %33 = tt.splat %c4 : index -> tensor<16x16xindex>
      %34 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %35 = tt.splat %c2_i32 : i32 -> tensor<16x16xi32>
      %36 = arith.divsi %31, %35 : tensor<16x16xi32>
      %37 = arith.index_cast %36 : tensor<16x16xi32> to tensor<16x16xindex>
      %38 = tt.splat %c8 : index -> tensor<16x16xindex>
      %39 = arith.muli %37, %38 : tensor<16x16xindex>
      %40 = tt.addptr %5, %39 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %41 = arith.remsi %31, %35 : tensor<16x16xi32>
      %42 = tt.splat %c0_i32 : i32 -> tensor<16x16xi32>
      %43 = arith.cmpi eq, %41, %42 : tensor<16x16xi32>
      %44 = arith.select %43, %42, %32 : tensor<16x16xi1>, tensor<16x16xi32>
      %45 = arith.index_cast %44 : tensor<16x16xi32> to tensor<16x16xindex>
      %46 = arith.muli %45, %33 : tensor<16x16xindex>
      %47 = arith.index_cast %46 : tensor<16x16xindex> to tensor<16x16xi64>
      %48 = arith.divsi %47, %34 : tensor<16x16xi64>
      %49 = tt.addptr %40, %48 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %50 = tt.addptr %49, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %51 = tt.addptr %49, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %52 = tt.addptr %49, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %53 = tt.splat %6 : i32 -> tensor<16x16xi32>
      %54 = arith.addi %53, %36 : tensor<16x16xi32>
      %55 = tt.splat %arg5 : i32 -> tensor<16x16xi32>
      %56 = arith.muli %54, %55 : tensor<16x16xi32>
      %57 = arith.index_cast %arg6 : index to i32
      %58 = arith.muli %57, %c8_i32 : i32
      %59 = tt.splat %58 : i32 -> tensor<16x16xi32>
      %60 = arith.addi %59, %44 : tensor<16x16xi32>
      %61 = arith.addi %56, %60 : tensor<16x16xi32>
      %62 = arith.index_cast %61 : tensor<16x16xi32> to tensor<16x16xindex>
      %63 = arith.muli %62, %33 : tensor<16x16xindex>
      %64 = arith.index_cast %63 : tensor<16x16xindex> to tensor<16x16xi64>
      %65 = arith.divsi %64, %34 : tensor<16x16xi64>
      %66 = tt.addptr %arg0, %65 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %67 = tt.load %66 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %49, %67 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %68 = tt.addptr %66, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %69 = tt.load %68 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %52, %69 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %70 = tt.addptr %66, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %71 = tt.load %70 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %51, %71 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %72 = tt.addptr %66, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %73 = tt.load %72 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %50, %73 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %74 = affine.for %arg8 = 0 to 8 iter_args(%arg9 = %arg7) -> (tensor<16x16x8x8xf32>) {
        %75 = affine.for %arg10 = 0 to 8 iter_args(%arg11 = %arg9) -> (tensor<16x16x8x8xf32>) {
          %76 = arith.muli %12, %38 : tensor<16x16xindex>
          %77 = tt.splat %arg10 : index -> tensor<16x16xindex>
          %78 = arith.addi %77, %76 : tensor<16x16xindex>
          %79 = arith.muli %78, %38 : tensor<16x16xindex>
          %80 = tt.splat %arg8 : index -> tensor<16x16xindex>
          %81 = arith.addi %79, %80 : tensor<16x16xindex>
          %82 = tt.addptr %5, %81 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
          %83 = tt.load %82 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %84 = affine.for %arg12 = 0 to 8 iter_args(%arg13 = %arg11) -> (tensor<16x16x8x8xf32>) {
            %85 = arith.muli %10, %38 : tensor<16x16xindex>
            %86 = tt.splat %c128 : index -> tensor<16x16xindex>
            %87 = arith.muli %80, %86 : tensor<16x16xindex>
            %88 = arith.addi %85, %87 : tensor<16x16xindex>
            %89 = tt.splat %arg12 : index -> tensor<16x16xindex>
            %90 = arith.addi %88, %89 : tensor<16x16xindex>
            %91 = arith.index_cast %0 : i32 to index
            %92 = tt.splat %91 : index -> tensor<16x16xindex>
            %93 = arith.muli %92, %86 : tensor<16x16xindex>
            %94 = arith.addi %90, %93 : tensor<16x16xindex>
            %95 = tt.splat %c2 : index -> tensor<16x16xindex>
            %96 = arith.muli %10, %95 : tensor<16x16xindex>
            %97 = tt.splat %c32 : index -> tensor<16x16xindex>
            %98 = arith.muli %80, %97 : tensor<16x16xindex>
            %99 = arith.addi %96, %98 : tensor<16x16xindex>
            %100 = arith.floordivsi %89, %33 : tensor<16x16xindex>
            %101 = arith.addi %99, %100 : tensor<16x16xindex>
            %102 = tt.splat %c16 : index -> tensor<16x16xindex>
            %103 = arith.floordivsi %101, %102 : tensor<16x16xindex>
            %104 = tt.splat %c-64 : index -> tensor<16x16xindex>
            %105 = arith.muli %103, %104 : tensor<16x16xindex>
            %106 = arith.addi %94, %105 : tensor<16x16xindex>
            %107 = tt.splat %c64 : index -> tensor<16x16xindex>
            %108 = arith.floordivsi %90, %107 : tensor<16x16xindex>
            %109 = arith.muli %108, %107 : tensor<16x16xindex>
            %110 = arith.addi %106, %109 : tensor<16x16xindex>
            %111 = arith.muli %103, %102 : tensor<16x16xindex>
            %112 = arith.subi %101, %111 : tensor<16x16xindex>
            %113 = arith.muli %108, %102 : tensor<16x16xindex>
            %114 = arith.addi %112, %113 : tensor<16x16xindex>
            %115 = arith.floordivsi %114, %97 : tensor<16x16xindex>
            %116 = tt.splat %c-128 : index -> tensor<16x16xindex>
            %117 = arith.muli %115, %116 : tensor<16x16xindex>
            %118 = arith.addi %110, %117 : tensor<16x16xindex>
            %119 = arith.floordivsi %108, %102 : tensor<16x16xindex>
            %120 = tt.splat %c-8 : index -> tensor<16x16xindex>
            %121 = arith.muli %119, %120 : tensor<16x16xindex>
            %122 = tt.splat %arg6 : index -> tensor<16x16xindex>
            %123 = arith.muli %122, %38 : tensor<16x16xindex>
            %124 = arith.addi %121, %123 : tensor<16x16xindex>
            %125 = arith.addi %124, %115 : tensor<16x16xindex>
            %126 = arith.index_cast %arg4 : i32 to index
            %127 = tt.splat %126 : index -> tensor<16x16xindex>
            %128 = arith.muli %125, %127 : tensor<16x16xindex>
            %129 = arith.addi %118, %128 : tensor<16x16xindex>
            %130 = tt.addptr %arg1, %129 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %131 = tt.load %130 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %132 = arith.mulf %83, %131 : tensor<16x16xf32>
            %133 = tt.extract %arg13[%arg10, %arg12] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
            %134 = arith.addf %133, %132 : tensor<16x16xf32>
            %135 = tt.insert %134 into %arg13[%arg10, %arg12] : tensor<16x16xf32>, tensor<16x16x8x8xf32> -> tensor<16x16x8x8xf32>
            affine.yield %135 : tensor<16x16x8x8xf32>
          }
          affine.yield %84 : tensor<16x16x8x8xf32>
        }
        affine.yield %75 : tensor<16x16x8x8xf32>
      }
      affine.yield %74 : tensor<16x16x8x8xf32>
    }
    %18 = arith.index_cast %10 : tensor<16x16xindex> to tensor<16x16xi32>
    %19 = arith.index_cast %12 : tensor<16x16xindex> to tensor<16x16xi32>
    %20 = tt.splat %c8_i32 : i32 -> tensor<16x16xi32>
    %21 = arith.muli %19, %20 : tensor<16x16xi32>
    %22 = tt.splat %6 : i32 -> tensor<16x16xi32>
    %23 = arith.addi %22, %21 : tensor<16x16xi32>
    %24 = arith.muli %18, %20 : tensor<16x16xi32>
    %25 = tt.splat %7 : i32 -> tensor<16x16xi32>
    %26 = arith.addi %25, %24 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 8 {
      %27 = arith.index_cast %arg6 : index to i32
      %28 = tt.splat %27 : i32 -> tensor<16x16xi32>
      %29 = arith.addi %23, %28 : tensor<16x16xi32>
      %30 = tt.splat %arg4 : i32 -> tensor<16x16xi32>
      %31 = arith.muli %29, %30 : tensor<16x16xi32>
      affine.for %arg7 = 0 to 8 step 4 {
        %32 = arith.index_cast %arg7 : index to i32
        %33 = tt.splat %32 : i32 -> tensor<16x16xi32>
        %34 = arith.addi %26, %33 : tensor<16x16xi32>
        %35 = arith.addi %31, %34 : tensor<16x16xi32>
        %36 = arith.index_cast %35 : tensor<16x16xi32> to tensor<16x16xindex>
        %37 = tt.splat %c4 : index -> tensor<16x16xindex>
        %38 = arith.muli %36, %37 : tensor<16x16xindex>
        %39 = arith.index_cast %38 : tensor<16x16xindex> to tensor<16x16xi64>
        %40 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %41 = arith.divsi %39, %40 : tensor<16x16xi64>
        %42 = tt.addptr %arg2, %41 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %43 = tt.extract %17[%arg6, %arg7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tt.store %42, %43 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %44 = affine.apply #map()[%arg6, %arg7]
        %45 = affine.apply #map1()[%arg6, %arg7]
        %46 = tt.extract %17[%44, %45] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        %47 = tt.addptr %42, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %47, %46 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %48 = affine.apply #map2()[%arg6, %arg7]
        %49 = affine.apply #map3()[%arg6, %arg7]
        %50 = tt.extract %17[%48, %49] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        %51 = tt.addptr %42, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %51, %50 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %52 = affine.apply #map4()[%arg6, %arg7]
        %53 = affine.apply #map5()[%arg6, %arg7]
        %54 = tt.extract %17[%52, %53] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        %55 = tt.addptr %42, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %55, %54 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
    }
    return
  }
}
