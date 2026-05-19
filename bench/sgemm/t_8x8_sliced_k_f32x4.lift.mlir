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
    %14 = tt.expand_dims %11, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %15 = tt.broadcast %14 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %16 = tt.expand_dims %15, 2 : tensor<16x16x8xindex> -> tensor<16x16x1x8xindex>
    %17 = tt.broadcast %16 : tensor<16x16x1x8xindex> -> tensor<16x16x8x8xindex>
    %18 = tt.splat %c1024 : index -> tensor<16x16x8x8xindex>
    %19 = arith.muli %17, %18 : tensor<16x16x8x8xindex>
    %20 = tt.expand_dims %13, 2 : tensor<16x16xindex> -> tensor<16x16x1xindex>
    %21 = tt.broadcast %20 : tensor<16x16x1xindex> -> tensor<16x16x8xindex>
    %22 = tt.expand_dims %21, 2 : tensor<16x16x8xindex> -> tensor<16x16x1x8xindex>
    %23 = tt.broadcast %22 : tensor<16x16x1x8xindex> -> tensor<16x16x8x8xindex>
    %24 = tt.splat %c64 : index -> tensor<16x16x8x8xindex>
    %25 = arith.muli %23, %24 : tensor<16x16x8x8xindex>
    %26 = tt.make_range 0 to 8 : tensor<8xindex>
    %27 = tt.expand_dims %26, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %28 = tt.expand_dims %27, 0 : tensor<1x8xindex> -> tensor<1x1x8xindex>
    %29 = tt.expand_dims %28, 0 : tensor<1x1x8xindex> -> tensor<1x1x1x8xindex>
    %30 = tt.broadcast %29 : tensor<1x1x1x8xindex> -> tensor<16x16x8x8xindex>
    %31 = tt.splat %c8 : index -> tensor<16x16x8x8xindex>
    %32 = arith.muli %30, %31 : tensor<16x16x8x8xindex>
    %33 = tt.expand_dims %26, 1 : tensor<8xindex> -> tensor<8x1xindex>
    %34 = tt.broadcast %33 : tensor<8x1xindex> -> tensor<8x8xindex>
    %35 = tt.expand_dims %34, 0 : tensor<8x8xindex> -> tensor<1x8x8xindex>
    %36 = tt.expand_dims %35, 0 : tensor<1x8x8xindex> -> tensor<1x1x8x8xindex>
    %37 = tt.broadcast %36 : tensor<1x1x8x8xindex> -> tensor<16x16x8x8xindex>
    %38 = arith.addi %32, %37 : tensor<16x16x8x8xindex>
    %39 = arith.addi %25, %38 : tensor<16x16x8x8xindex>
    %40 = arith.addi %19, %39 : tensor<16x16x8x8xindex>
    %41 = tt.addptr %8, %40 : !tt.ptr<f32>, tensor<16x16x8x8xindex> -> tensor<16x16x8x8x!tt.ptr<f32>>
    %42 = tt.splat %cst : f32 -> tensor<16x16x8x8xf32>
    tt.store %41, %42 : tensor<16x16x8x8x!tt.ptr<f32>>, tensor<16x16x8x8xf32>
    %43:8 = affine.for %arg6 = 0 to %4 iter_args(%arg7 = %42, %arg8 = %42, %arg9 = %42, %arg10 = %42, %arg11 = %42, %arg12 = %42, %arg13 = %42, %arg14 = %42) -> (tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>) {
      %53 = arith.index_cast %13 : tensor<16x16xindex> to tensor<16x16xi32>
      %54 = tt.splat %c16_i32 : i32 -> tensor<16x16xi32>
      %55 = arith.muli %53, %54 : tensor<16x16xi32>
      %56 = arith.index_cast %11 : tensor<16x16xindex> to tensor<16x16xi32>
      %57 = arith.addi %55, %56 : tensor<16x16xi32>
      %58 = tt.splat %c4_i32 : i32 -> tensor<16x16xi32>
      %59 = tt.splat %c4 : index -> tensor<16x16xindex>
      %60 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
      %61 = tt.splat %c2_i32 : i32 -> tensor<16x16xi32>
      %62 = arith.divsi %57, %61 : tensor<16x16xi32>
      %63 = arith.index_cast %62 : tensor<16x16xi32> to tensor<16x16xindex>
      %64 = tt.splat %c8 : index -> tensor<16x16xindex>
      %65 = arith.muli %63, %64 : tensor<16x16xindex>
      %66 = tt.addptr %5, %65 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %67 = arith.remsi %57, %61 : tensor<16x16xi32>
      %68 = tt.splat %c0_i32 : i32 -> tensor<16x16xi32>
      %69 = arith.cmpi eq, %67, %68 : tensor<16x16xi32>
      %70 = arith.select %69, %68, %58 : tensor<16x16xi1>, tensor<16x16xi32>
      %71 = arith.index_cast %70 : tensor<16x16xi32> to tensor<16x16xindex>
      %72 = arith.muli %71, %59 : tensor<16x16xindex>
      %73 = arith.index_cast %72 : tensor<16x16xindex> to tensor<16x16xi64>
      %74 = arith.divsi %73, %60 : tensor<16x16xi64>
      %75 = tt.addptr %66, %74 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %76 = tt.addptr %75, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %77 = tt.addptr %75, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %78 = tt.addptr %75, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %79 = tt.splat %6 : i32 -> tensor<16x16xi32>
      %80 = arith.addi %79, %62 : tensor<16x16xi32>
      %81 = tt.splat %arg5 : i32 -> tensor<16x16xi32>
      %82 = arith.muli %80, %81 : tensor<16x16xi32>
      %83 = arith.index_cast %arg6 : index to i32
      %84 = arith.muli %83, %c8_i32 : i32
      %85 = tt.splat %84 : i32 -> tensor<16x16xi32>
      %86 = arith.addi %85, %70 : tensor<16x16xi32>
      %87 = arith.addi %82, %86 : tensor<16x16xi32>
      %88 = arith.index_cast %87 : tensor<16x16xi32> to tensor<16x16xindex>
      %89 = arith.muli %88, %59 : tensor<16x16xindex>
      %90 = arith.index_cast %89 : tensor<16x16xindex> to tensor<16x16xi64>
      %91 = arith.divsi %90, %60 : tensor<16x16xi64>
      %92 = tt.addptr %arg0, %91 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
      %93 = tt.load %92 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %75, %93 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %94 = tt.addptr %92, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %95 = tt.load %94 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %78, %95 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %96 = tt.addptr %92, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %97 = tt.load %96 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %77, %97 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %98 = tt.addptr %92, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      %99 = tt.load %98 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
      tt.store %76, %99 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      %100:8 = affine.for %arg15 = 0 to 8 iter_args(%arg16 = %arg7, %arg17 = %arg8, %arg18 = %arg9, %arg19 = %arg10, %arg20 = %arg11, %arg21 = %arg12, %arg22 = %arg13, %arg23 = %arg14) -> (tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>) {
        %101:8 = affine.for %arg24 = 0 to 8 iter_args(%arg25 = %arg16, %arg26 = %arg17, %arg27 = %arg18, %arg28 = %arg19, %arg29 = %arg20, %arg30 = %arg21, %arg31 = %arg22, %arg32 = %arg23) -> (tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>) {
          %102 = arith.muli %13, %64 : tensor<16x16xindex>
          %103 = tt.splat %arg24 : index -> tensor<16x16xindex>
          %104 = arith.addi %103, %102 : tensor<16x16xindex>
          %105 = arith.muli %104, %64 : tensor<16x16xindex>
          %106 = tt.splat %arg15 : index -> tensor<16x16xindex>
          %107 = arith.addi %105, %106 : tensor<16x16xindex>
          %108 = tt.addptr %5, %107 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
          %109 = tt.load %108 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
          %110:8 = affine.for %arg33 = 0 to 8 iter_args(%arg34 = %arg25, %arg35 = %arg26, %arg36 = %arg27, %arg37 = %arg28, %arg38 = %arg29, %arg39 = %arg30, %arg40 = %arg31, %arg41 = %arg32) -> (tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>) {
            %111 = arith.muli %11, %64 : tensor<16x16xindex>
            %112 = tt.splat %c128 : index -> tensor<16x16xindex>
            %113 = arith.muli %106, %112 : tensor<16x16xindex>
            %114 = arith.addi %111, %113 : tensor<16x16xindex>
            %115 = tt.splat %arg33 : index -> tensor<16x16xindex>
            %116 = arith.addi %114, %115 : tensor<16x16xindex>
            %117 = arith.index_cast %0 : i32 to index
            %118 = tt.splat %117 : index -> tensor<16x16xindex>
            %119 = arith.muli %118, %112 : tensor<16x16xindex>
            %120 = arith.addi %116, %119 : tensor<16x16xindex>
            %121 = tt.splat %c2 : index -> tensor<16x16xindex>
            %122 = arith.muli %11, %121 : tensor<16x16xindex>
            %123 = tt.splat %c32 : index -> tensor<16x16xindex>
            %124 = arith.muli %106, %123 : tensor<16x16xindex>
            %125 = arith.addi %122, %124 : tensor<16x16xindex>
            %126 = arith.floordivsi %115, %59 : tensor<16x16xindex>
            %127 = arith.addi %125, %126 : tensor<16x16xindex>
            %128 = tt.splat %c16 : index -> tensor<16x16xindex>
            %129 = arith.floordivsi %127, %128 : tensor<16x16xindex>
            %130 = tt.splat %c-64 : index -> tensor<16x16xindex>
            %131 = arith.muli %129, %130 : tensor<16x16xindex>
            %132 = arith.addi %120, %131 : tensor<16x16xindex>
            %133 = tt.splat %c64 : index -> tensor<16x16xindex>
            %134 = arith.floordivsi %116, %133 : tensor<16x16xindex>
            %135 = arith.muli %134, %133 : tensor<16x16xindex>
            %136 = arith.addi %132, %135 : tensor<16x16xindex>
            %137 = arith.muli %129, %128 : tensor<16x16xindex>
            %138 = arith.subi %127, %137 : tensor<16x16xindex>
            %139 = arith.muli %134, %128 : tensor<16x16xindex>
            %140 = arith.addi %138, %139 : tensor<16x16xindex>
            %141 = arith.floordivsi %140, %123 : tensor<16x16xindex>
            %142 = tt.splat %c-128 : index -> tensor<16x16xindex>
            %143 = arith.muli %141, %142 : tensor<16x16xindex>
            %144 = arith.addi %136, %143 : tensor<16x16xindex>
            %145 = arith.floordivsi %134, %128 : tensor<16x16xindex>
            %146 = tt.splat %c-8 : index -> tensor<16x16xindex>
            %147 = arith.muli %145, %146 : tensor<16x16xindex>
            %148 = tt.splat %arg6 : index -> tensor<16x16xindex>
            %149 = arith.muli %148, %64 : tensor<16x16xindex>
            %150 = arith.addi %147, %149 : tensor<16x16xindex>
            %151 = arith.addi %150, %141 : tensor<16x16xindex>
            %152 = arith.index_cast %arg4 : i32 to index
            %153 = tt.splat %152 : index -> tensor<16x16xindex>
            %154 = arith.muli %151, %153 : tensor<16x16xindex>
            %155 = arith.addi %144, %154 : tensor<16x16xindex>
            %156 = tt.addptr %arg1, %155 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %157 = tt.load %156 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %158 = arith.mulf %109, %157 : tensor<16x16xf32>
            %159 = arith.muli %arg24, %c8 : index
            %160 = arith.addi %159, %arg33 : index
            %161 = arith.muli %13, %133 : tensor<16x16xindex>
            %162 = tt.splat %160 : index -> tensor<16x16xindex>
            %163 = arith.addi %161, %162 : tensor<16x16xindex>
            %164 = tt.splat %c1024 : index -> tensor<16x16xindex>
            %165 = arith.muli %11, %164 : tensor<16x16xindex>
            %166 = arith.addi %165, %163 : tensor<16x16xindex>
            %167 = tt.addptr %8, %166 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %168 = tt.load %167 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %169 = arith.addf %168, %158 : tensor<16x16xf32>
            tt.store %167, %169 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
            affine.yield %arg34, %arg35, %arg36, %arg37, %arg38, %arg39, %arg40, %arg41 : tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>
          }
          affine.yield %110#0, %110#1, %110#2, %110#3, %110#4, %110#5, %110#6, %110#7 : tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>
        }
        affine.yield %101#0, %101#1, %101#2, %101#3, %101#4, %101#5, %101#6, %101#7 : tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>
      }
      affine.yield %100#0, %100#1, %100#2, %100#3, %100#4, %100#5, %100#6, %100#7 : tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>, tensor<16x16x8x8xf32>
    }
    %44 = arith.index_cast %11 : tensor<16x16xindex> to tensor<16x16xi32>
    %45 = arith.index_cast %13 : tensor<16x16xindex> to tensor<16x16xi32>
    %46 = tt.splat %c8_i32 : i32 -> tensor<16x16xi32>
    %47 = arith.muli %45, %46 : tensor<16x16xi32>
    %48 = tt.splat %6 : i32 -> tensor<16x16xi32>
    %49 = arith.addi %48, %47 : tensor<16x16xi32>
    %50 = arith.muli %44, %46 : tensor<16x16xi32>
    %51 = tt.splat %7 : i32 -> tensor<16x16xi32>
    %52 = arith.addi %51, %50 : tensor<16x16xi32>
    affine.for %arg6 = 0 to 8 {
      %53 = arith.index_cast %arg6 : index to i32
      %54 = tt.splat %53 : i32 -> tensor<16x16xi32>
      %55 = arith.addi %49, %54 : tensor<16x16xi32>
      %56 = tt.splat %arg4 : i32 -> tensor<16x16xi32>
      %57 = arith.muli %55, %56 : tensor<16x16xi32>
      %58 = tt.splat %c1024 : index -> tensor<16x16xindex>
      %59 = arith.muli %11, %58 : tensor<16x16xindex>
      %60 = tt.addptr %8, %59 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %61 = tt.splat %c64 : index -> tensor<16x16xindex>
      %62 = arith.muli %13, %61 : tensor<16x16xindex>
      %63 = tt.addptr %60, %62 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
      %64 = arith.muli %arg6, %c8 : index
      %65 = tt.addptr %63, %64 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
      affine.for %arg7 = 0 to 8 step 4 {
        %66 = arith.index_cast %arg7 : index to i32
        %67 = tt.splat %66 : i32 -> tensor<16x16xi32>
        %68 = arith.addi %52, %67 : tensor<16x16xi32>
        %69 = arith.addi %57, %68 : tensor<16x16xi32>
        %70 = arith.index_cast %69 : tensor<16x16xi32> to tensor<16x16xindex>
        %71 = tt.splat %c4 : index -> tensor<16x16xindex>
        %72 = arith.muli %70, %71 : tensor<16x16xindex>
        %73 = arith.index_cast %72 : tensor<16x16xindex> to tensor<16x16xi64>
        %74 = tt.splat %c4_i64 : i64 -> tensor<16x16xi64>
        %75 = arith.divsi %73, %74 : tensor<16x16xi64>
        %76 = tt.addptr %arg2, %75 : !tt.ptr<f32>, tensor<16x16xi64> -> tensor<16x16x!tt.ptr<f32>>
        %77 = arith.muli %arg7, %c4 : index
        %78 = arith.index_cast %77 : index to i64
        %79 = arith.divsi %78, %c4_i64 : i64
        %80 = tt.addptr %65, %79 : tensor<16x16x!tt.ptr<f32>>, i64 -> tensor<16x16x!tt.ptr<f32>>
        %81 = tt.load %80 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        tt.store %76, %81 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %82 = tt.addptr %80, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %83 = tt.load %82 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %84 = tt.addptr %76, %c1 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %84, %83 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %85 = tt.addptr %80, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %86 = tt.load %85 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %87 = tt.addptr %76, %c2 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %87, %86 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
        %88 = tt.addptr %80, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        %89 = tt.load %88 : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %90 = tt.addptr %76, %c3 : tensor<16x16x!tt.ptr<f32>>, index -> tensor<16x16x!tt.ptr<f32>>
        tt.store %90, %89 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
    }
    return
  }
}
