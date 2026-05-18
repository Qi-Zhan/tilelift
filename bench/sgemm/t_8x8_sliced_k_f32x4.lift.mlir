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
    %c1024 = arith.constant 1024 : index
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
    %8 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8, 8>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %9 = tt.make_range 0 to 16 : tensor<16xindex>
    %10 = tt.expand_dims %9, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %11 = tt.broadcast %10 : tensor<16x1xindex> -> tensor<16x16xindex>
    %12 = tt.expand_dims %9, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %13 = tt.broadcast %12 : tensor<1x16xindex> -> tensor<16x16xindex>
    %14 = tt.splat %cst : f32 -> tensor<16x16x8x8xf32>
    %15 = affine.for %arg6 = 0 to %4 iter_args(%arg7 = %14) -> (tensor<16x16x8x8xf32>) {
      %25 = arith.index_cast %13 : tensor<16x16xindex> to tensor<16x16xi32>
      %26 = tt.splat %c16_i32 : i32 -> tensor<16x16xi32>
      %27 = arith.muli %25, %26 : tensor<16x16xi32>
      %28 = arith.index_cast %11 : tensor<16x16xindex> to tensor<16x16xi32>
      %29 = arith.addi %27, %28 : tensor<16x16xi32>
      %30 = tt.splat %c4_i32 : i32 -> tensor<16x16xi32>
      %31 = tt.splat %c4 : index -> tensor<16x16xindex>
      %32 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %33 = tt.splat %c2_i32 : i32 -> tensor<16x16xi32>
      %34 = arith.divsi %29, %33 : tensor<16x16xi32>
      %35 = arith.index_cast %34 : tensor<16x16xi32> to tensor<16x16xindex>
      %36 = tt.splat %c8 : index -> tensor<16x16xindex>
      %37 = arith.muli %35, %36 : tensor<16x16xindex>
      %38 = tt.addptr %5, %37 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %39 = arith.remsi %29, %33 : tensor<16x16xi32>
      %40 = tt.splat %c0_i32 : i32 -> tensor<16x16xi32>
      %41 = arith.cmpi eq, %39, %40 : tensor<16x16xi32>
      %42 = arith.select %41, %40, %30 : tensor<16x16xi1>, tensor<16x16xi32>
      %43 = arith.index_cast %42 : tensor<16x16xi32> to tensor<16x16xindex>
      %44 = arith.muli %43, %31 : tensor<16x16xindex>
      %45 = arith.index_cast %44 : tensor<16x16xindex> to tensor<16x16xi64>
      %46 = arith.divsi %45, %32 : tensor<16x16xi64>
      %47 = tt.addptr %38, %46 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %48 = tt.addptr %47, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %49 = tt.addptr %47, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %50 = tt.addptr %47, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %51 = tt.splat %6 : i32 -> tensor<16x16xi32>
      %52 = arith.addi %51, %34 : tensor<16x16xi32>
      %53 = tt.splat %arg5 : i32 -> tensor<16x16xi32>
      %54 = arith.muli %52, %53 : tensor<16x16xi32>
      %55 = arith.index_cast %arg6 : index to i32
      %56 = arith.muli %55, %c8_i32 : i32
      %57 = tt.splat %56 : i32 -> tensor<16x16xi32>
      %58 = arith.addi %57, %42 : tensor<16x16xi32>
      %59 = arith.addi %54, %58 : tensor<16x16xi32>
      %60 = arith.index_cast %59 : tensor<16x16xi32> to tensor<16x16xindex>
      %61 = arith.muli %60, %31 : tensor<16x16xindex>
      %62 = arith.index_cast %61 : tensor<16x16xindex> to tensor<16x16xi64>
      %63 = arith.divsi %62, %32 : tensor<16x16xi64>
      %64 = tt.addptr %arg0, %63 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %65 = tt.load %64 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %47, %65 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %66 = tt.addptr %64, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %67 = tt.load %66 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %50, %67 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %68 = tt.addptr %64, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %69 = tt.load %68 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %49, %69 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %70 = tt.addptr %64, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %71 = tt.load %70 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %48, %71 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %72 = affine.for %arg8 = 0 to 8 iter_args(%arg9 = %arg7) -> (tensor<16x16x8x8xf32>) {
        %73 = affine.for %arg10 = 0 to 8 iter_args(%arg11 = %arg9) -> (tensor<16x16x8x8xf32>) {
          %74 = arith.muli %13, %36 : tensor<16x16xindex>
          %75 = tt.splat %arg10 : index -> tensor<16x16xindex>
          %76 = arith.addi %75, %74 : tensor<16x16xindex>
          %77 = arith.muli %76, %36 : tensor<16x16xindex>
          %78 = tt.splat %arg8 : index -> tensor<16x16xindex>
          %79 = arith.addi %77, %78 : tensor<16x16xindex>
          %80 = tt.addptr %5, %79 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
          %81 = tt.load %80 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %82 = affine.for %arg12 = 0 to 8 iter_args(%arg13 = %arg11) -> (tensor<16x16x8x8xf32>) {
            %83 = arith.muli %11, %36 : tensor<16x16xindex>
            %84 = tt.splat %c128 : index -> tensor<16x16xindex>
            %85 = arith.muli %78, %84 : tensor<16x16xindex>
            %86 = arith.addi %83, %85 : tensor<16x16xindex>
            %87 = tt.splat %arg12 : index -> tensor<16x16xindex>
            %88 = arith.addi %86, %87 : tensor<16x16xindex>
            %89 = arith.index_cast %0 : i32 to index
            %90 = tt.splat %89 : index -> tensor<16x16xindex>
            %91 = arith.muli %90, %84 : tensor<16x16xindex>
            %92 = arith.addi %88, %91 : tensor<16x16xindex>
            %93 = tt.splat %c2 : index -> tensor<16x16xindex>
            %94 = arith.muli %11, %93 : tensor<16x16xindex>
            %95 = tt.splat %c32 : index -> tensor<16x16xindex>
            %96 = arith.muli %78, %95 : tensor<16x16xindex>
            %97 = arith.addi %94, %96 : tensor<16x16xindex>
            %98 = arith.floordivsi %87, %31 : tensor<16x16xindex>
            %99 = arith.addi %97, %98 : tensor<16x16xindex>
            %100 = tt.splat %c16 : index -> tensor<16x16xindex>
            %101 = arith.floordivsi %99, %100 : tensor<16x16xindex>
            %102 = tt.splat %c-64 : index -> tensor<16x16xindex>
            %103 = arith.muli %101, %102 : tensor<16x16xindex>
            %104 = arith.addi %92, %103 : tensor<16x16xindex>
            %105 = tt.splat %c64 : index -> tensor<16x16xindex>
            %106 = arith.floordivsi %88, %105 : tensor<16x16xindex>
            %107 = arith.muli %106, %105 : tensor<16x16xindex>
            %108 = arith.addi %104, %107 : tensor<16x16xindex>
            %109 = arith.muli %101, %100 : tensor<16x16xindex>
            %110 = arith.subi %99, %109 : tensor<16x16xindex>
            %111 = arith.muli %106, %100 : tensor<16x16xindex>
            %112 = arith.addi %110, %111 : tensor<16x16xindex>
            %113 = arith.floordivsi %112, %95 : tensor<16x16xindex>
            %114 = tt.splat %c-128 : index -> tensor<16x16xindex>
            %115 = arith.muli %113, %114 : tensor<16x16xindex>
            %116 = arith.addi %108, %115 : tensor<16x16xindex>
            %117 = arith.floordivsi %106, %100 : tensor<16x16xindex>
            %118 = tt.splat %c-8 : index -> tensor<16x16xindex>
            %119 = arith.muli %117, %118 : tensor<16x16xindex>
            %120 = tt.splat %arg6 : index -> tensor<16x16xindex>
            %121 = arith.muli %120, %36 : tensor<16x16xindex>
            %122 = arith.addi %119, %121 : tensor<16x16xindex>
            %123 = arith.addi %122, %113 : tensor<16x16xindex>
            %124 = arith.index_cast %arg4 : i32 to index
            %125 = tt.splat %124 : index -> tensor<16x16xindex>
            %126 = arith.muli %123, %125 : tensor<16x16xindex>
            %127 = arith.addi %116, %126 : tensor<16x16xindex>
            %128 = tt.addptr %arg1, %127 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %129 = tt.load %128 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %130 = arith.mulf %81, %129 : tensor<16x16xf32>
            %131 = arith.muli %arg10, %c8 : index
            %132 = arith.addi %131, %arg12 : index
            %133 = arith.muli %13, %105 : tensor<16x16xindex>
            %134 = tt.splat %132 : index -> tensor<16x16xindex>
            %135 = arith.addi %133, %134 : tensor<16x16xindex>
            %136 = tt.splat %c1024 : index -> tensor<16x16xindex>
            %137 = arith.muli %11, %136 : tensor<16x16xindex>
            %138 = arith.addi %137, %135 : tensor<16x16xindex>
            %139 = tt.addptr %8, %138 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %140 = tt.load %139 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %141 = arith.addf %140, %130 : tensor<16x16xf32>
            tt.store %139, %141 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
            affine.yield %arg13 : tensor<16x16x8x8xf32>
          }
          affine.yield %82 : tensor<16x16x8x8xf32>
        }
        affine.yield %73 : tensor<16x16x8x8xf32>
      }
      affine.yield %72 : tensor<16x16x8x8xf32>
    }
    %16 = arith.index_cast %11 : tensor<16x16xindex> to tensor<16x16xi32>
    %17 = arith.index_cast %13 : tensor<16x16xindex> to tensor<16x16xi32>
    %18 = tt.splat %c8_i32 : i32 -> tensor<16x16xi32>
    %19 = arith.muli %17, %18 : tensor<16x16xi32>
    %20 = tt.splat %6 : i32 -> tensor<16x16xi32>
    %21 = arith.addi %20, %19 : tensor<16x16xi32>
    %22 = arith.muli %16, %18 : tensor<16x16xi32>
    %23 = tt.splat %7 : i32 -> tensor<16x16xi32>
    %24 = arith.addi %23, %22 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 8 {
      %25 = arith.index_cast %arg6 : index to i32
      %26 = tt.splat %25 : i32 -> tensor<16x16xi32>
      %27 = arith.addi %21, %26 : tensor<16x16xi32>
      %28 = tt.splat %arg4 : i32 -> tensor<16x16xi32>
      %29 = arith.muli %27, %28 : tensor<16x16xi32>
      %30 = tt.splat %c1024 : index -> tensor<16x16xindex>
      %31 = arith.muli %11, %30 : tensor<16x16xindex>
      %32 = tt.addptr %8, %31 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %33 = tt.splat %c64 : index -> tensor<16x16xindex>
      %34 = arith.muli %13, %33 : tensor<16x16xindex>
      %35 = tt.addptr %32, %34 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %36 = arith.muli %arg6, %c8 : index
      %37 = tt.addptr %35, %36 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      affine.for %arg7 = 0 to 8 step 4 {
        %38 = arith.index_cast %arg7 : index to i32
        %39 = tt.splat %38 : i32 -> tensor<16x16xi32>
        %40 = arith.addi %24, %39 : tensor<16x16xi32>
        %41 = arith.addi %29, %40 : tensor<16x16xi32>
        %42 = arith.index_cast %41 : tensor<16x16xi32> to tensor<16x16xindex>
        %43 = tt.splat %c4 : index -> tensor<16x16xindex>
        %44 = arith.muli %42, %43 : tensor<16x16xindex>
        %45 = arith.index_cast %44 : tensor<16x16xindex> to tensor<16x16xi64>
        %46 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %47 = arith.divsi %45, %46 : tensor<16x16xi64>
        %48 = tt.addptr %arg2, %47 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %49 = arith.muli %arg7, %c4 : index
        %50 = arith.index_cast %49 : index to i64
        %51 = arith.divsi %50, %c4_i64 : i64
        %52 = tt.addptr %37, %51 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
        %53 = tt.load %52 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %48, %53 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %54 = tt.addptr %52, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %55 = tt.load %54 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %56 = tt.addptr %48, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %56, %55 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %57 = tt.addptr %52, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %58 = tt.load %57 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %59 = tt.addptr %48, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %59, %58 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %60 = tt.addptr %52, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %61 = tt.load %60 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %62 = tt.addptr %48, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %62, %61 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
    }
    return
  }
}
