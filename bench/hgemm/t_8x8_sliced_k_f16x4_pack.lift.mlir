module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hgemm_t_8x8_sliced_k_f16x4_pack(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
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
      func.call @launch_hgemm_t_8x8_sliced_k_f16x4_pack_block(%6, %7, %8, %arg3, %arg4, %arg5) : (!tt.ptr<f16>, !tt.ptr<f16>, !tt.ptr<f16>, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hgemm_t_8x8_sliced_k_f16x4_pack_block(%arg0: !tt.ptr<f16>, %arg1: !tt.ptr<f16>, %arg2: !tt.ptr<f16>, %arg3: i32, %arg4: i32, %arg5: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.extracted_block, tile.source_func = @launch_hgemm_t_8x8_sliced_k_f16x4_pack} {
    %c-64 = arith.constant -64 : index
    %c16 = arith.constant 16 : index
    %c1024 = arith.constant 1024 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c16_i32 = arith.constant 16 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %c8 = arith.constant 8 : index
    %c7 = arith.constant 7 : index
    %c-1 = arith.constant -1 : index
    %c32 = arith.constant 32 : index
    %c-8 = arith.constant -8 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c-128 = arith.constant -128 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = tt.get_program_id y : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %arg3 : i32 to index
    %5 = arith.index_cast %arg4 : i32 to index
    %6 = arith.index_cast %arg5 : i32 to index
    %7 = arith.subi %c-8, %6 : index
    %8 = arith.addi %6, %c7 : index
    %9 = arith.cmpi slt, %8, %c0 : index
    %10 = arith.select %9, %7, %8 : index
    %11 = arith.divsi %10, %c8 : index
    %12 = arith.subi %c-1, %11 : index
    %13 = arith.select %9, %12, %11 : index
    %14 = tt.make_ptr {tile.alloc_shape = array<i64: 128, 8>, tile.alloca, tile.ptr_id = 0 : i64} : <f16>
    %15 = arith.muli %2, %c128_i32 : i32
    %16 = arith.muli %0, %c128_i32 : i32
    %17 = tt.make_ptr {tile.alloc_shape = array<i64: 16, 16, 8, 8>, tile.alloca, tile.ptr_id = 2 : i64} : <f32>
    %18 = arith.muli %3, %c128 : index
    %19 = arith.subi %18, %4 : index
    %20 = arith.cmpi sge, %19, %c0 : index
    %21 = arith.cmpi sge, %16, %arg4 : i32
    %22 = arith.cmpi slt, %19, %c0 : index
    %23 = arith.andi %22, %21 : i1
    %24 = arith.ori %20, %23 : i1
    %25 = arith.xori %24, %true : i1
    %26 = tt.make_range 0 to 16 : tensor<16xindex>
    %27 = tt.expand_dims %26, 1 : tensor<16xindex> -> tensor<16x1xindex>
    %28 = tt.broadcast %27 : tensor<16x1xindex> -> tensor<16x16xindex>
    %29 = tt.expand_dims %26, 0 : tensor<16xindex> -> tensor<1x16xindex>
    %30 = tt.broadcast %29 : tensor<1x16xindex> -> tensor<16x16xindex>
    affine.for %arg6 = 0 to 8 {
      affine.for %arg7 = 0 to 8 {
        %31 = arith.muli %arg6, %c8 : index
        %32 = arith.addi %31, %arg7 : index
        %33 = tt.splat %c64 : index -> tensor<16x16xindex>
        %34 = arith.muli %30, %33 : tensor<16x16xindex>
        %35 = tt.splat %32 : index -> tensor<16x16xindex>
        %36 = arith.addi %34, %35 : tensor<16x16xindex>
        %37 = tt.splat %c1024 : index -> tensor<16x16xindex>
        %38 = arith.muli %28, %37 : tensor<16x16xindex>
        %39 = arith.addi %38, %36 : tensor<16x16xindex>
        %40 = tt.addptr %17, %39 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        %41 = tt.splat %cst : f32 -> tensor<16x16xf32>
        %42 = tt.splat %25 : i1 -> tensor<16x16xi1>
        tt.store %40, %41 mask %42 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
      }
    }
    affine.for %arg6 = 0 to %13 {
      %31 = arith.index_cast %30 : tensor<16x16xindex> to tensor<16x16xi32>
      %32 = tt.splat %c16_i32 : i32 -> tensor<16x16xi32>
      %33 = arith.muli %31, %32 : tensor<16x16xi32>
      %34 = arith.index_cast %28 : tensor<16x16xindex> to tensor<16x16xi32>
      %35 = arith.addi %33, %34 : tensor<16x16xi32>
      %36 = tt.splat %c3 : index -> tensor<16x16xindex>
      %37 = tt.splat %c2 : index -> tensor<16x16xindex>
      %38 = tt.splat %c1 : index -> tensor<16x16xindex>
      %39 = tt.splat %c2_i32 : i32 -> tensor<16x16xi32>
      %40 = arith.remsi %35, %39 : tensor<16x16xi32>
      %41 = tt.splat %c0_i32 : i32 -> tensor<16x16xi32>
      %42 = arith.cmpi eq, %40, %41 : tensor<16x16xi32>
      %43 = tt.splat %c4_i32 : i32 -> tensor<16x16xi32>
      %44 = arith.select %42, %41, %43 : tensor<16x16xi1>, tensor<16x16xi32>
      %45 = arith.index_cast %44 : tensor<16x16xi32> to tensor<16x16xindex>
      %46 = arith.addi %45, %36 : tensor<16x16xindex>
      %47 = arith.addi %45, %37 : tensor<16x16xindex>
      %48 = arith.addi %45, %38 : tensor<16x16xindex>
      %49 = arith.divsi %35, %39 : tensor<16x16xi32>
      %50 = arith.index_cast %49 : tensor<16x16xi32> to tensor<16x16xindex>
      %51 = tt.splat %15 : i32 -> tensor<16x16xi32>
      %52 = arith.addi %51, %49 : tensor<16x16xi32>
      %53 = tt.splat %arg5 : i32 -> tensor<16x16xi32>
      %54 = arith.muli %52, %53 : tensor<16x16xi32>
      %55 = arith.index_cast %54 : tensor<16x16xi32> to tensor<16x16xindex>
      %56 = arith.muli %arg6, %c8 : index
      %57 = tt.splat %56 : index -> tensor<16x16xindex>
      %58 = arith.addi %57, %55 : tensor<16x16xindex>
      %59 = arith.addi %58, %45 : tensor<16x16xindex>
      %60 = tt.addptr %arg0, %59 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      %61 = tt.splat %25 : i1 -> tensor<16x16xi1>
      %62 = tt.load %60 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>> -> tensor<16x16xf16>
      %63 = tt.splat %c8 : index -> tensor<16x16xindex>
      %64 = arith.muli %50, %63 : tensor<16x16xindex>
      %65 = arith.addi %64, %45 : tensor<16x16xindex>
      %66 = tt.addptr %14, %65 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %66, %62 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %67 = arith.addi %59, %38 : tensor<16x16xindex>
      %68 = tt.addptr %arg0, %67 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      %69 = tt.load %68 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>> -> tensor<16x16xf16>
      %70 = arith.addi %64, %48 : tensor<16x16xindex>
      %71 = tt.addptr %14, %70 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %71, %69 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %72 = arith.addi %59, %37 : tensor<16x16xindex>
      %73 = tt.addptr %arg0, %72 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      %74 = tt.load %73 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>> -> tensor<16x16xf16>
      %75 = arith.addi %64, %47 : tensor<16x16xindex>
      %76 = tt.addptr %14, %75 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %76, %74 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %77 = arith.addi %59, %36 : tensor<16x16xindex>
      %78 = tt.addptr %arg0, %77 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      %79 = tt.load %78 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>> -> tensor<16x16xf16>
      %80 = arith.addi %64, %46 : tensor<16x16xindex>
      %81 = tt.addptr %14, %80 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
      tt.store %81, %79 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      %82 = tt.splat %c64 : index -> tensor<16x16xindex>
      %83 = arith.muli %30, %82 : tensor<16x16xindex>
      affine.for %arg7 = 0 to 8 {
        affine.for %arg8 = 0 to 8 {
          affine.for %arg9 = 0 to 8 {
            %84 = arith.muli %30, %63 : tensor<16x16xindex>
            %85 = tt.splat %arg8 : index -> tensor<16x16xindex>
            %86 = arith.addi %85, %84 : tensor<16x16xindex>
            %87 = arith.muli %86, %63 : tensor<16x16xindex>
            %88 = tt.splat %arg7 : index -> tensor<16x16xindex>
            %89 = arith.addi %87, %88 : tensor<16x16xindex>
            %90 = tt.addptr %14, %89 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
            %91 = tt.load %90 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>> -> tensor<16x16xf16>
            %92 = arith.muli %28, %63 : tensor<16x16xindex>
            %93 = tt.splat %c128 : index -> tensor<16x16xindex>
            %94 = arith.muli %88, %93 : tensor<16x16xindex>
            %95 = arith.addi %92, %94 : tensor<16x16xindex>
            %96 = tt.splat %arg9 : index -> tensor<16x16xindex>
            %97 = arith.addi %95, %96 : tensor<16x16xindex>
            %98 = tt.splat %1 : index -> tensor<16x16xindex>
            %99 = arith.muli %98, %93 : tensor<16x16xindex>
            %100 = arith.addi %97, %99 : tensor<16x16xindex>
            %101 = arith.muli %28, %37 : tensor<16x16xindex>
            %102 = tt.splat %c32 : index -> tensor<16x16xindex>
            %103 = arith.muli %88, %102 : tensor<16x16xindex>
            %104 = arith.addi %101, %103 : tensor<16x16xindex>
            %105 = tt.splat %c4 : index -> tensor<16x16xindex>
            %106 = arith.floordivsi %96, %105 : tensor<16x16xindex>
            %107 = arith.addi %104, %106 : tensor<16x16xindex>
            %108 = tt.splat %c16 : index -> tensor<16x16xindex>
            %109 = arith.floordivsi %107, %108 : tensor<16x16xindex>
            %110 = tt.splat %c-64 : index -> tensor<16x16xindex>
            %111 = arith.muli %109, %110 : tensor<16x16xindex>
            %112 = arith.addi %100, %111 : tensor<16x16xindex>
            %113 = arith.floordivsi %97, %82 : tensor<16x16xindex>
            %114 = arith.muli %113, %82 : tensor<16x16xindex>
            %115 = arith.addi %112, %114 : tensor<16x16xindex>
            %116 = arith.muli %109, %108 : tensor<16x16xindex>
            %117 = arith.subi %107, %116 : tensor<16x16xindex>
            %118 = arith.muli %113, %108 : tensor<16x16xindex>
            %119 = arith.addi %117, %118 : tensor<16x16xindex>
            %120 = arith.floordivsi %119, %102 : tensor<16x16xindex>
            %121 = tt.splat %c-128 : index -> tensor<16x16xindex>
            %122 = arith.muli %120, %121 : tensor<16x16xindex>
            %123 = arith.addi %115, %122 : tensor<16x16xindex>
            %124 = arith.floordivsi %113, %108 : tensor<16x16xindex>
            %125 = tt.splat %c-8 : index -> tensor<16x16xindex>
            %126 = arith.muli %124, %125 : tensor<16x16xindex>
            %127 = tt.splat %arg6 : index -> tensor<16x16xindex>
            %128 = arith.muli %127, %63 : tensor<16x16xindex>
            %129 = arith.addi %126, %128 : tensor<16x16xindex>
            %130 = arith.addi %129, %120 : tensor<16x16xindex>
            %131 = tt.splat %5 : index -> tensor<16x16xindex>
            %132 = arith.muli %130, %131 : tensor<16x16xindex>
            %133 = arith.addi %123, %132 : tensor<16x16xindex>
            %134 = tt.addptr %arg1, %133 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
            %135 = tt.load %134 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>> -> tensor<16x16xf16>
            %136 = arith.muli %arg8, %c8 : index
            %137 = arith.addi %136, %arg9 : index
            %138 = tt.splat %137 : index -> tensor<16x16xindex>
            %139 = arith.addi %83, %138 : tensor<16x16xindex>
            %140 = tt.splat %c1024 : index -> tensor<16x16xindex>
            %141 = arith.muli %28, %140 : tensor<16x16xindex>
            %142 = arith.addi %141, %139 : tensor<16x16xindex>
            %143 = tt.addptr %17, %142 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
            %144 = tt.load %143 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
            %145 = arith.extf %91 : tensor<16x16xf16> to tensor<16x16xf32>
            %146 = arith.extf %135 : tensor<16x16xf16> to tensor<16x16xf32>
            %147 = arith.mulf %145, %146 : tensor<16x16xf32>
            %148 = arith.addf %147, %144 : tensor<16x16xf32>
            tt.store %143, %148 mask %61 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xf32>
          }
        }
      }
    }
    affine.for %arg6 = 0 to 8 {
      affine.for %arg7 = 0 to 8 step 4 {
        %31 = arith.muli %arg6, %c8 : index
        %32 = arith.addi %31, %arg7 : index
        %33 = tt.splat %c64 : index -> tensor<16x16xindex>
        %34 = arith.muli %30, %33 : tensor<16x16xindex>
        %35 = tt.splat %32 : index -> tensor<16x16xindex>
        %36 = arith.addi %34, %35 : tensor<16x16xindex>
        %37 = tt.splat %c1024 : index -> tensor<16x16xindex>
        %38 = arith.muli %28, %37 : tensor<16x16xindex>
        %39 = arith.addi %38, %36 : tensor<16x16xindex>
        %40 = tt.addptr %17, %39 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        %41 = tt.splat %25 : i1 -> tensor<16x16xi1>
        %42 = tt.load %40 mask %41 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %43 = arith.truncf %42 : tensor<16x16xf32> to tensor<16x16xf16>
        %44 = tt.splat %c8 : index -> tensor<16x16xindex>
        %45 = arith.muli %28, %44 : tensor<16x16xindex>
        %46 = tt.splat %arg7 : index -> tensor<16x16xindex>
        %47 = arith.addi %46, %45 : tensor<16x16xindex>
        %48 = arith.muli %1, %c128 : index
        %49 = tt.splat %48 : index -> tensor<16x16xindex>
        %50 = arith.addi %47, %49 : tensor<16x16xindex>
        %51 = arith.muli %30, %44 : tensor<16x16xindex>
        %52 = tt.splat %arg6 : index -> tensor<16x16xindex>
        %53 = arith.addi %52, %51 : tensor<16x16xindex>
        %54 = tt.splat %18 : index -> tensor<16x16xindex>
        %55 = arith.addi %53, %54 : tensor<16x16xindex>
        %56 = tt.splat %5 : index -> tensor<16x16xindex>
        %57 = arith.muli %55, %56 : tensor<16x16xindex>
        %58 = arith.addi %50, %57 : tensor<16x16xindex>
        %59 = tt.addptr %arg2, %58 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
        tt.store %59, %43 mask %41 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
        %60 = arith.addi %arg7, %c1 : index
        %61 = arith.addi %31, %60 : index
        %62 = tt.splat %61 : index -> tensor<16x16xindex>
        %63 = arith.addi %34, %62 : tensor<16x16xindex>
        %64 = arith.addi %38, %63 : tensor<16x16xindex>
        %65 = tt.addptr %17, %64 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        %66 = tt.load %65 mask %41 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %67 = arith.truncf %66 : tensor<16x16xf32> to tensor<16x16xf16>
        %68 = tt.splat %c1 : index -> tensor<16x16xindex>
        %69 = arith.addi %58, %68 : tensor<16x16xindex>
        %70 = tt.addptr %arg2, %69 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
        tt.store %70, %67 mask %41 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
        %71 = arith.addi %arg7, %c2 : index
        %72 = arith.addi %31, %71 : index
        %73 = tt.splat %72 : index -> tensor<16x16xindex>
        %74 = arith.addi %34, %73 : tensor<16x16xindex>
        %75 = arith.addi %38, %74 : tensor<16x16xindex>
        %76 = tt.addptr %17, %75 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        %77 = tt.load %76 mask %41 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %78 = arith.truncf %77 : tensor<16x16xf32> to tensor<16x16xf16>
        %79 = tt.splat %c2 : index -> tensor<16x16xindex>
        %80 = arith.addi %58, %79 : tensor<16x16xindex>
        %81 = tt.addptr %arg2, %80 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
        tt.store %81, %78 mask %41 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
        %82 = arith.addi %arg7, %c3 : index
        %83 = arith.addi %31, %82 : index
        %84 = tt.splat %83 : index -> tensor<16x16xindex>
        %85 = arith.addi %34, %84 : tensor<16x16xindex>
        %86 = arith.addi %38, %85 : tensor<16x16xindex>
        %87 = tt.addptr %17, %86 : !tt.ptr<f32>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f32>>
        %88 = tt.load %87 mask %41 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f32>> -> tensor<16x16xf32>
        %89 = arith.truncf %88 : tensor<16x16xf32> to tensor<16x16xf16>
        %90 = tt.splat %c3 : index -> tensor<16x16xindex>
        %91 = arith.addi %58, %90 : tensor<16x16xindex>
        %92 = tt.addptr %arg2, %91 : !tt.ptr<f16>, tensor<16x16xindex> -> tensor<16x16x!tt.ptr<f16>>
        tt.store %92, %89 mask %41 : tensor<16x16xi1> : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xf16>
      }
    }
    return
  }
}
