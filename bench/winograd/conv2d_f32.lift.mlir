module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_winograd_conv2d_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    affine.parallel (%arg5, %arg6) = (0, 0) to (16, 64) {
      %0 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %1 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %2 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      func.call @launch_hecbench_master_winograd_conv2d_f32_block(%0, %1, %2, %arg3, %arg4) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_winograd_conv2d_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32, %arg4: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 32, 8>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_winograd_conv2d_f32} {
    %c1022 = arith.constant 1022 : index
    %c65408 = arith.constant 65408 : index
    %c2044 = arith.constant 2044 : index
    %c-1022 = arith.constant -1022 : index
    %c32 = arith.constant 32 : index
    %c12 = arith.constant 12 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c1024 = arith.constant 1024 : index
    %c65536 = arith.constant 65536 : index
    %c2048 = arith.constant 2048 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %c128 = arith.constant 128 : index
    %c-1024 = arith.constant -1024 : index
    %c64 = arith.constant 64 : index
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %c8_i32 = arith.constant 8 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %c1022_i32 = arith.constant 1022 : i32
    %true = arith.constant true
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    %5 = arith.index_cast %arg4 : i32 to index
    %6 = arith.muli %2, %c8_i32 : i32
    %7 = tt.make_range 0 to 32 : tensor<32xindex>
    %8 = tt.expand_dims %7, 1 : tensor<32xindex> -> tensor<32x1xindex>
    %9 = tt.broadcast %8 : tensor<32x1xindex> -> tensor<32x8xindex>
    %10 = tt.make_range 0 to 8 : tensor<8xindex>
    %11 = tt.expand_dims %10, 0 : tensor<8xindex> -> tensor<1x8xindex>
    %12 = tt.broadcast %11 : tensor<1x8xindex> -> tensor<32x8xindex>
    %13 = tt.make_ptr {tile.alloc_context_rank = 2 : i64, tile.alloc_shape = array<i64: 32, 8, 2, 2>, tile.alloca, tile.ptr_id = 0 : i64} : <f32>
    %14 = tt.make_ptr {tile.alloc_context_rank = 2 : i64, tile.alloc_shape = array<i64: 32, 8, 2, 4>, tile.alloca, tile.ptr_id = 1 : i64} : <f32>
    %15 = tt.make_ptr {tile.alloc_context_rank = 2 : i64, tile.alloc_shape = array<i64: 32, 8, 4, 4>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %16 = tt.make_ptr {tile.alloc_context_rank = 2 : i64, tile.alloc_shape = array<i64: 32, 8, 4, 4>, tile.alloca, tile.ptr_id = 3 : i64} : <f32>
    %17 = tt.make_ptr {tile.alloc_context_rank = 2 : i64, tile.alloc_shape = array<i64: 32, 8, 4, 4>, tile.alloca, tile.ptr_id = 4 : i64} : <f32>
    %18 = arith.index_cast %12 : tensor<32x8xindex> to tensor<32x8xi32>
    %19 = tt.splat %6 : i32 -> tensor<32x8xi32>
    %20 = arith.addi %19, %18 : tensor<32x8xi32>
    %21 = tt.splat %arg4 : i32 -> tensor<32x8xi32>
    %22 = arith.addi %20, %21 : tensor<32x8xi32>
    %23 = tt.splat %c2_i32 : i32 -> tensor<32x8xi32>
    %24 = arith.muli %22, %23 : tensor<32x8xi32>
    affine.for %arg5 = 0 to 4 {
      affine.for %arg6 = 0 to 4 {
        %99 = tt.splat %c2 : index -> tensor<32x8xindex>
        %100 = arith.muli %9, %99 : tensor<32x8xindex>
        %101 = arith.muli %1, %c64 : index
        %102 = tt.splat %101 : index -> tensor<32x8xindex>
        %103 = arith.addi %100, %102 : tensor<32x8xindex>
        %104 = tt.splat %arg5 : index -> tensor<32x8xindex>
        %105 = arith.addi %103, %104 : tensor<32x8xindex>
        %106 = arith.muli %4, %c2 : index
        %107 = tt.splat %106 : index -> tensor<32x8xindex>
        %108 = arith.addi %105, %107 : tensor<32x8xindex>
        %109 = tt.splat %c-1024 : index -> tensor<32x8xindex>
        %110 = arith.addi %108, %109 : tensor<32x8xindex>
        %111 = tt.splat %c0 : index -> tensor<32x8xindex>
        %112 = arith.cmpi sle, %111, %110 : tensor<32x8xindex>
        %113 = arith.index_cast %arg6 : index to i32
        %114 = tt.splat %113 : i32 -> tensor<32x8xi32>
        %115 = arith.addi %24, %114 : tensor<32x8xi32>
        %116 = tt.splat %c1024_i32 : i32 -> tensor<32x8xi32>
        %117 = arith.cmpi sge, %115, %116 : tensor<32x8xi32>
        %118 = tt.splat %true : i1 -> tensor<32x8xi1>
        %119 = arith.select %112, %118, %117 : tensor<32x8xi1>, tensor<32x8xi1>
        %120 = tt.splat %c128 : index -> tensor<32x8xindex>
        %121 = arith.muli %9, %120 : tensor<32x8xindex>
        %122 = tt.splat %c16 : index -> tensor<32x8xindex>
        %123 = arith.muli %12, %122 : tensor<32x8xindex>
        %124 = arith.addi %121, %123 : tensor<32x8xindex>
        %125 = arith.muli %arg5, %c4 : index
        %126 = tt.splat %125 : index -> tensor<32x8xindex>
        %127 = arith.addi %124, %126 : tensor<32x8xindex>
        %128 = tt.splat %arg6 : index -> tensor<32x8xindex>
        %129 = arith.addi %127, %128 : tensor<32x8xindex>
        %130 = tt.addptr %17, %129 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
        %131 = tt.splat %cst : f32 -> tensor<32x8xf32>
        tt.store %130, %131 mask %119 : tensor<32x8xi1> : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
        %132 = arith.xori %119, %118 : tensor<32x8xi1>
        %133 = tt.splat %c2048 : index -> tensor<32x8xindex>
        %134 = arith.muli %9, %133 : tensor<32x8xindex>
        %135 = arith.muli %12, %99 : tensor<32x8xindex>
        %136 = arith.addi %134, %135 : tensor<32x8xindex>
        %137 = arith.muli %1, %c65536 : index
        %138 = tt.splat %137 : index -> tensor<32x8xindex>
        %139 = arith.addi %136, %138 : tensor<32x8xindex>
        %140 = arith.muli %arg5, %c1024 : index
        %141 = tt.splat %140 : index -> tensor<32x8xindex>
        %142 = arith.addi %139, %141 : tensor<32x8xindex>
        %143 = arith.addi %142, %128 : tensor<32x8xindex>
        %144 = arith.muli %3, %c16 : index
        %145 = tt.splat %144 : index -> tensor<32x8xindex>
        %146 = arith.addi %143, %145 : tensor<32x8xindex>
        %147 = arith.muli %4, %c2048 : index
        %148 = tt.splat %147 : index -> tensor<32x8xindex>
        %149 = arith.addi %146, %148 : tensor<32x8xindex>
        %150 = arith.muli %5, %c2 : index
        %151 = tt.splat %150 : index -> tensor<32x8xindex>
        %152 = arith.addi %149, %151 : tensor<32x8xindex>
        %153 = tt.addptr %arg0, %152 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
        %154 = tt.load %153 mask %132 : tensor<32x8xi1> : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
        tt.store %130, %154 mask %132 : tensor<32x8xi1> : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      }
    }
    affine.for %arg5 = 0 to 4 {
      %99 = tt.splat %c128 : index -> tensor<32x8xindex>
      %100 = arith.muli %9, %99 : tensor<32x8xindex>
      %101 = tt.splat %c16 : index -> tensor<32x8xindex>
      %102 = arith.muli %12, %101 : tensor<32x8xindex>
      %103 = arith.addi %100, %102 : tensor<32x8xindex>
      %104 = tt.splat %arg5 : index -> tensor<32x8xindex>
      %105 = arith.addi %103, %104 : tensor<32x8xindex>
      %106 = tt.addptr %17, %105 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %107 = tt.load %106 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %108 = tt.splat %c8 : index -> tensor<32x8xindex>
      %109 = arith.addi %105, %108 : tensor<32x8xindex>
      %110 = tt.addptr %17, %109 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %111 = tt.load %110 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %112 = arith.subf %107, %111 : tensor<32x8xf32>
      %113 = tt.addptr %16, %105 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %113, %112 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      %114 = tt.splat %c4 : index -> tensor<32x8xindex>
      %115 = arith.addi %105, %114 : tensor<32x8xindex>
      %116 = tt.addptr %17, %115 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %117 = tt.load %116 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %118 = arith.addf %117, %111 : tensor<32x8xf32>
      %119 = tt.addptr %16, %115 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %119, %118 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      %120 = arith.negf %117 : tensor<32x8xf32>
      %121 = arith.addf %120, %111 : tensor<32x8xf32>
      %122 = tt.addptr %16, %109 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %122, %121 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      %123 = tt.splat %c12 : index -> tensor<32x8xindex>
      %124 = arith.addi %105, %123 : tensor<32x8xindex>
      %125 = tt.addptr %17, %124 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %126 = tt.load %125 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %127 = arith.subf %117, %126 : tensor<32x8xf32>
      %128 = tt.addptr %16, %124 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %128, %127 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
    }
    affine.for %arg5 = 0 to 4 {
      %99 = tt.splat %c128 : index -> tensor<32x8xindex>
      %100 = arith.muli %9, %99 : tensor<32x8xindex>
      %101 = tt.splat %c16 : index -> tensor<32x8xindex>
      %102 = arith.muli %12, %101 : tensor<32x8xindex>
      %103 = arith.addi %100, %102 : tensor<32x8xindex>
      %104 = arith.muli %arg5, %c4 : index
      %105 = tt.splat %104 : index -> tensor<32x8xindex>
      %106 = arith.addi %103, %105 : tensor<32x8xindex>
      %107 = tt.addptr %16, %106 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %108 = tt.load %107 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %109 = tt.splat %c2 : index -> tensor<32x8xindex>
      %110 = arith.addi %106, %109 : tensor<32x8xindex>
      %111 = tt.addptr %16, %110 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %112 = tt.load %111 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %113 = arith.subf %108, %112 : tensor<32x8xf32>
      %114 = tt.addptr %15, %106 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %114, %113 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      %115 = tt.splat %c1 : index -> tensor<32x8xindex>
      %116 = arith.addi %106, %115 : tensor<32x8xindex>
      %117 = tt.addptr %16, %116 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %118 = tt.load %117 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %119 = arith.addf %118, %112 : tensor<32x8xf32>
      %120 = tt.addptr %15, %116 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %120, %119 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      %121 = arith.negf %118 : tensor<32x8xf32>
      %122 = arith.addf %121, %112 : tensor<32x8xf32>
      %123 = tt.addptr %15, %110 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %123, %122 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      %124 = tt.splat %c3 : index -> tensor<32x8xindex>
      %125 = arith.addi %106, %124 : tensor<32x8xindex>
      %126 = tt.addptr %16, %125 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %127 = tt.load %126 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %128 = arith.subf %118, %127 : tensor<32x8xf32>
      %129 = tt.addptr %15, %125 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %129, %128 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
    }
    affine.for %arg5 = 0 to 4 {
      %99 = tt.splat %c128 : index -> tensor<32x8xindex>
      %100 = arith.muli %9, %99 : tensor<32x8xindex>
      %101 = tt.splat %c16 : index -> tensor<32x8xindex>
      %102 = arith.muli %12, %101 : tensor<32x8xindex>
      %103 = arith.addi %100, %102 : tensor<32x8xindex>
      %104 = tt.splat %arg5 : index -> tensor<32x8xindex>
      %105 = arith.addi %103, %104 : tensor<32x8xindex>
      %106 = tt.addptr %15, %105 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %107 = tt.load %106 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %108 = tt.addptr %arg1, %arg5 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %109 = tt.load %108 : !tt.ptr<f32> -> f32
      %110 = tt.splat %109 : f32 -> tensor<32x8xf32>
      %111 = arith.mulf %107, %110 : tensor<32x8xf32>
      %112 = tt.splat %c4 : index -> tensor<32x8xindex>
      %113 = arith.addi %105, %112 : tensor<32x8xindex>
      %114 = tt.addptr %15, %113 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %115 = tt.load %114 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %116 = arith.addi %arg5, %c4 : index
      %117 = tt.addptr %arg1, %116 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %118 = tt.load %117 : !tt.ptr<f32> -> f32
      %119 = tt.splat %118 : f32 -> tensor<32x8xf32>
      %120 = arith.mulf %115, %119 : tensor<32x8xf32>
      %121 = arith.addf %111, %120 : tensor<32x8xf32>
      %122 = tt.splat %c8 : index -> tensor<32x8xindex>
      %123 = arith.addi %105, %122 : tensor<32x8xindex>
      %124 = tt.addptr %15, %123 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %125 = tt.load %124 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %126 = arith.addi %arg5, %c8 : index
      %127 = tt.addptr %arg1, %126 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %128 = tt.load %127 : !tt.ptr<f32> -> f32
      %129 = tt.splat %128 : f32 -> tensor<32x8xf32>
      %130 = arith.mulf %125, %129 : tensor<32x8xf32>
      %131 = arith.addf %121, %130 : tensor<32x8xf32>
      %132 = tt.splat %c64 : index -> tensor<32x8xindex>
      %133 = arith.muli %9, %132 : tensor<32x8xindex>
      %134 = arith.muli %12, %122 : tensor<32x8xindex>
      %135 = arith.addi %133, %134 : tensor<32x8xindex>
      %136 = arith.addi %135, %104 : tensor<32x8xindex>
      %137 = tt.addptr %14, %136 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %137, %131 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      %138 = arith.subf %120, %130 : tensor<32x8xf32>
      %139 = tt.splat %c12 : index -> tensor<32x8xindex>
      %140 = arith.addi %105, %139 : tensor<32x8xindex>
      %141 = tt.addptr %15, %140 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %142 = tt.load %141 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %143 = arith.addi %arg5, %c12 : index
      %144 = tt.addptr %arg1, %143 : !tt.ptr<f32>, index -> !tt.ptr<f32>
      %145 = tt.load %144 : !tt.ptr<f32> -> f32
      %146 = tt.splat %145 : f32 -> tensor<32x8xf32>
      %147 = arith.mulf %142, %146 : tensor<32x8xf32>
      %148 = arith.subf %138, %147 : tensor<32x8xf32>
      %149 = arith.addi %136, %112 : tensor<32x8xindex>
      %150 = tt.addptr %14, %149 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %150, %148 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
    }
    affine.for %arg5 = 0 to 2 {
      %99 = tt.splat %c64 : index -> tensor<32x8xindex>
      %100 = arith.muli %9, %99 : tensor<32x8xindex>
      %101 = tt.splat %c8 : index -> tensor<32x8xindex>
      %102 = arith.muli %12, %101 : tensor<32x8xindex>
      %103 = arith.addi %100, %102 : tensor<32x8xindex>
      %104 = arith.muli %arg5, %c4 : index
      %105 = tt.splat %104 : index -> tensor<32x8xindex>
      %106 = arith.addi %103, %105 : tensor<32x8xindex>
      %107 = tt.addptr %14, %106 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %108 = tt.load %107 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %109 = tt.splat %c1 : index -> tensor<32x8xindex>
      %110 = arith.addi %106, %109 : tensor<32x8xindex>
      %111 = tt.addptr %14, %110 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %112 = tt.load %111 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %113 = arith.addf %108, %112 : tensor<32x8xf32>
      %114 = tt.splat %c2 : index -> tensor<32x8xindex>
      %115 = arith.addi %106, %114 : tensor<32x8xindex>
      %116 = tt.addptr %14, %115 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %117 = tt.load %116 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %118 = arith.addf %113, %117 : tensor<32x8xf32>
      %119 = tt.splat %c32 : index -> tensor<32x8xindex>
      %120 = arith.muli %9, %119 : tensor<32x8xindex>
      %121 = tt.splat %c4 : index -> tensor<32x8xindex>
      %122 = arith.muli %12, %121 : tensor<32x8xindex>
      %123 = arith.addi %120, %122 : tensor<32x8xindex>
      %124 = arith.muli %arg5, %c2 : index
      %125 = tt.splat %124 : index -> tensor<32x8xindex>
      %126 = arith.addi %123, %125 : tensor<32x8xindex>
      %127 = tt.addptr %13, %126 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %127, %118 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
      %128 = arith.subf %112, %117 : tensor<32x8xf32>
      %129 = tt.splat %c3 : index -> tensor<32x8xindex>
      %130 = arith.addi %106, %129 : tensor<32x8xindex>
      %131 = tt.addptr %14, %130 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      %132 = tt.load %131 : tensor<32x8x!tt.ptr<f32>> -> tensor<32x8xf32>
      %133 = arith.subf %128, %132 : tensor<32x8xf32>
      %134 = arith.addi %126, %109 : tensor<32x8xindex>
      %135 = tt.addptr %13, %134 : !tt.ptr<f32>, tensor<32x8xindex> -> tensor<32x8x!tt.ptr<f32>>
      tt.store %135, %133 : tensor<32x8x!tt.ptr<f32>>, tensor<32x8xf32>
    }
    %25 = tt.expand_dims %9, 2 : tensor<32x8xindex> -> tensor<32x8x1xindex>
    %26 = tt.broadcast %25 : tensor<32x8x1xindex> -> tensor<32x8x2xindex>
    %27 = tt.expand_dims %26, 2 : tensor<32x8x2xindex> -> tensor<32x8x1x2xindex>
    %28 = tt.broadcast %27 : tensor<32x8x1x2xindex> -> tensor<32x8x2x2xindex>
    %29 = tt.splat %c2044 : index -> tensor<32x8x2x2xindex>
    %30 = arith.muli %28, %29 : tensor<32x8x2x2xindex>
    %31 = tt.expand_dims %12, 2 : tensor<32x8xindex> -> tensor<32x8x1xindex>
    %32 = tt.broadcast %31 : tensor<32x8x1xindex> -> tensor<32x8x2xindex>
    %33 = tt.expand_dims %32, 2 : tensor<32x8x2xindex> -> tensor<32x8x1x2xindex>
    %34 = tt.broadcast %33 : tensor<32x8x1x2xindex> -> tensor<32x8x2x2xindex>
    %35 = tt.splat %c2 : index -> tensor<32x8x2x2xindex>
    %36 = arith.muli %34, %35 : tensor<32x8x2x2xindex>
    %37 = arith.addi %30, %36 : tensor<32x8x2x2xindex>
    %38 = tt.splat %1 : index -> tensor<32x8x2x2xindex>
    %39 = tt.splat %c65408 : index -> tensor<32x8x2x2xindex>
    %40 = arith.muli %38, %39 : tensor<32x8x2x2xindex>
    %41 = arith.addi %37, %40 : tensor<32x8x2x2xindex>
    %42 = tt.splat %3 : index -> tensor<32x8x2x2xindex>
    %43 = tt.splat %c16 : index -> tensor<32x8x2x2xindex>
    %44 = arith.muli %42, %43 : tensor<32x8x2x2xindex>
    %45 = arith.addi %41, %44 : tensor<32x8x2x2xindex>
    %46 = tt.splat %4 : index -> tensor<32x8x2x2xindex>
    %47 = arith.muli %46, %29 : tensor<32x8x2x2xindex>
    %48 = arith.addi %45, %47 : tensor<32x8x2x2xindex>
    %49 = tt.splat %5 : index -> tensor<32x8x2x2xindex>
    %50 = arith.muli %49, %35 : tensor<32x8x2x2xindex>
    %51 = arith.addi %48, %50 : tensor<32x8x2x2xindex>
    %52 = tt.make_range 0 to 2 : tensor<2xindex>
    %53 = tt.expand_dims %52, 1 : tensor<2xindex> -> tensor<2x1xindex>
    %54 = tt.broadcast %53 : tensor<2x1xindex> -> tensor<2x2xindex>
    %55 = tt.expand_dims %54, 0 : tensor<2x2xindex> -> tensor<1x2x2xindex>
    %56 = tt.expand_dims %55, 0 : tensor<1x2x2xindex> -> tensor<1x1x2x2xindex>
    %57 = tt.broadcast %56 : tensor<1x1x2x2xindex> -> tensor<32x8x2x2xindex>
    %58 = arith.addi %51, %57 : tensor<32x8x2x2xindex>
    %59 = tt.expand_dims %52, 0 : tensor<2xindex> -> tensor<1x2xindex>
    %60 = tt.expand_dims %59, 0 : tensor<1x2xindex> -> tensor<1x1x2xindex>
    %61 = tt.expand_dims %60, 0 : tensor<1x1x2xindex> -> tensor<1x1x1x2xindex>
    %62 = tt.broadcast %61 : tensor<1x1x1x2xindex> -> tensor<32x8x2x2xindex>
    %63 = tt.splat %c1022 : index -> tensor<32x8x2x2xindex>
    %64 = arith.muli %62, %63 : tensor<32x8x2x2xindex>
    %65 = arith.addi %58, %64 : tensor<32x8x2x2xindex>
    %66 = tt.addptr %arg2, %65 : !tt.ptr<f32>, tensor<32x8x2x2xindex> -> tensor<32x8x2x2x!tt.ptr<f32>>
    %67 = tt.splat %c32 : index -> tensor<32x8x2x2xindex>
    %68 = arith.muli %28, %67 : tensor<32x8x2x2xindex>
    %69 = tt.splat %c4 : index -> tensor<32x8x2x2xindex>
    %70 = arith.muli %34, %69 : tensor<32x8x2x2xindex>
    %71 = arith.addi %68, %70 : tensor<32x8x2x2xindex>
    %72 = arith.addi %71, %57 : tensor<32x8x2x2xindex>
    %73 = arith.muli %62, %35 : tensor<32x8x2x2xindex>
    %74 = arith.addi %72, %73 : tensor<32x8x2x2xindex>
    %75 = tt.addptr %13, %74 : !tt.ptr<f32>, tensor<32x8x2x2xindex> -> tensor<32x8x2x2x!tt.ptr<f32>>
    %76 = tt.splat %c0 : index -> tensor<32x8x2x2xindex>
    %77 = arith.muli %28, %35 : tensor<32x8x2x2xindex>
    %78 = tt.splat %c64 : index -> tensor<32x8x2x2xindex>
    %79 = arith.muli %38, %78 : tensor<32x8x2x2xindex>
    %80 = arith.addi %77, %79 : tensor<32x8x2x2xindex>
    %81 = arith.muli %46, %35 : tensor<32x8x2x2xindex>
    %82 = arith.addi %80, %81 : tensor<32x8x2x2xindex>
    %83 = arith.addi %82, %62 : tensor<32x8x2x2xindex>
    %84 = tt.splat %c-1022 : index -> tensor<32x8x2x2xindex>
    %85 = arith.addi %83, %84 : tensor<32x8x2x2xindex>
    %86 = arith.cmpi sle, %76, %85 : tensor<32x8x2x2xindex>
    %87 = tt.splat %true : i1 -> tensor<32x8x2x2xi1>
    %88 = tt.expand_dims %24, 2 : tensor<32x8xi32> -> tensor<32x8x1xi32>
    %89 = tt.broadcast %88 : tensor<32x8x1xi32> -> tensor<32x8x2xi32>
    %90 = tt.expand_dims %89, 2 : tensor<32x8x2xi32> -> tensor<32x8x1x2xi32>
    %91 = tt.broadcast %90 : tensor<32x8x1x2xi32> -> tensor<32x8x2x2xi32>
    %92 = arith.index_cast %57 : tensor<32x8x2x2xindex> to tensor<32x8x2x2xi32>
    %93 = arith.addi %91, %92 : tensor<32x8x2x2xi32>
    %94 = tt.splat %c1022_i32 : i32 -> tensor<32x8x2x2xi32>
    %95 = arith.cmpi sge, %93, %94 : tensor<32x8x2x2xi32>
    %96 = arith.select %86, %87, %95 : tensor<32x8x2x2xi1>, tensor<32x8x2x2xi1>
    %97 = arith.xori %96, %87 : tensor<32x8x2x2xi1>
    %98 = tt.load %75 mask %97 : tensor<32x8x2x2xi1> : tensor<32x8x2x2x!tt.ptr<f32>> -> tensor<32x8x2x2xf32>
    tt.store %66, %98 mask %97 : tensor<32x8x2x2xi1> : tensor<32x8x2x2x!tt.ptr<f32>>, tensor<32x8x2x2xf32>
    return
  }
}
