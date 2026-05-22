module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<i64, dense<64> : vector<2xi32>>, #dlti.dl_entry<f80, dense<128> : vector<2xi32>>, #dlti.dl_entry<i8, dense<8> : vector<2xi32>>, #dlti.dl_entry<i16, dense<16> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi32>>, #dlti.dl_entry<i1, dense<8> : vector<2xi32>>, #dlti.dl_entry<f16, dense<16> : vector<2xi32>>, #dlti.dl_entry<f64, dense<64> : vector<2xi32>>, #dlti.dl_entry<i32, dense<32> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<270>, dense<32> : vector<4xi32>>, #dlti.dl_entry<f128, dense<128> : vector<2xi32>>, #dlti.dl_entry<!llvm.ptr<272>, dense<64> : vector<4xi32>>, #dlti.dl_entry<!llvm.ptr<271>, dense<32> : vector<4xi32>>, #dlti.dl_entry<"dlti.stack_alignment", 128 : i32>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128", llvm.target_triple = "x86_64-unknown-linux-gnu", polygeist.gpu_module.llvm.data_layout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64", polygeist.gpu_module.llvm.target_triple = "nvptx64-nvidia-cuda", "polygeist.target-cpu" = "x86-64", "polygeist.target-features" = "+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87", "polygeist.tune-cpu" = "generic"} {
  func.func @launch_hecbench_master_pool_avgpool2d_grad_f32(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c255_i32 = arith.constant 255 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.muli %arg4, %arg5 : i32
    %1 = arith.muli %0, %arg6 : i32
    %2 = arith.muli %1, %arg7 : i32
    %3 = arith.addi %2, %c255_i32 : i32
    %4 = arith.divsi %3, %c256_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    affine.parallel (%arg10) = (0) to (symbol(%5)) {
      %6 = tt.make_ptr {tile.source_arg = 0 : i32} : <f32>
      %7 = tt.make_ptr {tile.source_arg = 1 : i32} : <f32>
      %8 = tt.make_ptr {tile.source_arg = 2 : i32} : <f32>
      %9 = tt.make_ptr {tile.source_arg = 3 : i32} : <f32>
      func.call @launch_hecbench_master_pool_avgpool2d_grad_f32_block(%6, %7, %8, %9, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9) : (!tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, !tt.ptr<f32>, i32, i32, i32, i32, i32, i32) -> ()
    }
    return
  }
  func.func @launch_hecbench_master_pool_avgpool2d_grad_f32_block(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {llvm.linkage = #llvm.linkage<external>, tile.block_shape = array<i64: 256>, tile.block_threads = 256 : i64, tile.extracted_block, tile.source_func = @launch_hecbench_master_pool_avgpool2d_grad_f32} {
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c-256 = arith.constant -256 : index
    %c256 = arith.constant 256 : index
    %c-1 = arith.constant -1 : index
    %c256_i32 = arith.constant 256 : i32
    %c255_i32 = arith.constant 255 : i32
    %c1 = arith.constant 1 : index
    %c1_i32 = arith.constant 1 : i32
    %c11_i32 = arith.constant 11 : i32
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %c10_i32 = arith.constant 10 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c-10_i32 = arith.constant -10 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %arg4, %arg5 : i32
    %3 = arith.muli %2, %arg6 : i32
    %4 = arith.muli %3, %arg7 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.addi %4, %c255_i32 : i32
    %7 = arith.divsi %6, %c256_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = arith.muli %7, %c256_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = llvm.mlir.undef : f32
    %12 = arith.muli %0, %c256_i32 : i32
    %13 = tt.make_range 0 to 256 : tensor<256xindex>
    %14 = tt.splat %11 : f32 -> tensor<256xf32>
    %15 = arith.index_cast %13 : tensor<256xindex> to tensor<256xi32>
    %16 = tt.splat %12 : i32 -> tensor<256xi32>
    %17 = arith.addi %16, %15 : tensor<256xi32>
    %18 = arith.index_cast %17 : tensor<256xi32> to tensor<256xindex>
    %19 = affine.for %arg10 = 0 to 1 iter_args(%arg11 = %14) -> (tensor<256xf32>) {
      %20 = tt.splat %c-1 : index -> tensor<256xindex>
      %21 = arith.muli %13, %20 : tensor<256xindex>
      %22 = arith.muli %8, %c256 : index
      %23 = tt.splat %22 : index -> tensor<256xindex>
      %24 = arith.addi %21, %23 : tensor<256xindex>
      %25 = tt.splat %5 : index -> tensor<256xindex>
      %26 = arith.addi %24, %25 : tensor<256xindex>
      %27 = arith.muli %1, %c-256 : index
      %28 = tt.splat %27 : index -> tensor<256xindex>
      %29 = arith.addi %26, %28 : tensor<256xindex>
      %30 = arith.addi %29, %20 : tensor<256xindex>
      %31 = arith.divsi %30, %23 : tensor<256xindex>
      %32 = tt.splat %arg10 : index -> tensor<256xindex>
      %33 = arith.cmpi slt, %32, %31 : tensor<256xindex>
      %34 = arith.muli %arg10, %10 : index
      %35 = tt.splat %34 : index -> tensor<256xindex>
      %36 = arith.addi %18, %35 : tensor<256xindex>
      %37 = arith.index_cast %36 : tensor<256xindex> to tensor<256xi32>
      %38 = tt.splat %arg7 : i32 -> tensor<256xi32>
      %39 = arith.remsi %37, %38 : tensor<256xi32>
      %40 = tt.splat %c1_i32 : i32 -> tensor<256xi32>
      %41 = arith.addi %39, %40 : tensor<256xi32>
      %42 = arith.divsi %37, %38 : tensor<256xi32>
      %43 = tt.splat %arg6 : i32 -> tensor<256xi32>
      %44 = arith.remsi %42, %43 : tensor<256xi32>
      %45 = arith.addi %44, %40 : tensor<256xi32>
      %46 = arith.divsi %42, %43 : tensor<256xi32>
      %47 = tt.splat %arg5 : i32 -> tensor<256xi32>
      %48 = arith.remsi %46, %47 : tensor<256xi32>
      %49 = arith.divsi %46, %47 : tensor<256xi32>
      %50 = tt.splat %c11_i32 : i32 -> tensor<256xi32>
      %51 = arith.cmpi slt, %45, %50 : tensor<256xi32>
      %52 = tt.splat %c-10_i32 : i32 -> tensor<256xi32>
      %53 = arith.addi %44, %52 : tensor<256xi32>
      %54 = tt.splat %c4_i32 : i32 -> tensor<256xi32>
      %55 = arith.divsi %53, %54 : tensor<256xi32>
      %56 = arith.addi %55, %40 : tensor<256xi32>
      %57 = tt.splat %c0_i32 : i32 -> tensor<256xi32>
      %58 = arith.select %51, %57, %56 : tensor<256xi1>, tensor<256xi32>
      %59 = arith.cmpi slt, %41, %50 : tensor<256xi32>
      %60 = arith.addi %39, %52 : tensor<256xi32>
      %61 = arith.divsi %60, %54 : tensor<256xi32>
      %62 = arith.addi %61, %40 : tensor<256xi32>
      %63 = arith.select %59, %57, %62 : tensor<256xi1>, tensor<256xi32>
      %64 = arith.divsi %45, %54 : tensor<256xi32>
      %65 = arith.addi %64, %40 : tensor<256xi32>
      %66 = tt.splat %arg8 : i32 -> tensor<256xi32>
      %67 = arith.minsi %65, %66 : tensor<256xi32>
      %68 = arith.divsi %41, %54 : tensor<256xi32>
      %69 = arith.addi %68, %40 : tensor<256xi32>
      %70 = tt.splat %arg9 : i32 -> tensor<256xi32>
      %71 = arith.minsi %69, %70 : tensor<256xi32>
      %72 = tt.splat %cst : f32 -> tensor<256xf32>
      %73 = arith.select %33, %72, %arg11 : tensor<256xi1>, tensor<256xf32>
      %74 = arith.muli %49, %66 : tensor<256xi32>
      %75 = arith.muli %74, %70 : tensor<256xi32>
      %76 = arith.muli %75, %47 : tensor<256xi32>
      %77 = arith.muli %48, %66 : tensor<256xi32>
      %78 = arith.muli %77, %70 : tensor<256xi32>
      %79 = arith.addi %76, %78 : tensor<256xi32>
      %80 = arith.index_cast %79 : tensor<256xi32> to tensor<256xindex>
      %81 = arith.index_cast %67 : tensor<256xi32> to tensor<256xindex>
      %82 = arith.index_cast %58 : tensor<256xi32> to tensor<256xindex>
      %83 = arith.index_cast %71 : tensor<256xi32> to tensor<256xindex>
      %84 = arith.index_cast %63 : tensor<256xi32> to tensor<256xindex>
      %85 = scf.for %arg12 = %c0 to %c3 step %c1 iter_args(%arg13 = %73) -> (tensor<256xf32>) {
        %93 = tt.splat %arg12 : index -> tensor<256xindex>
        %94 = arith.addi %82, %93 : tensor<256xindex>
        %95 = arith.cmpi slt, %94, %81 : tensor<256xindex>
        %96 = arith.andi %33, %95 : tensor<256xi1>
        %97 = arith.index_cast %94 : tensor<256xindex> to tensor<256xi32>
        %98 = arith.muli %97, %54 : tensor<256xi32>
        %99 = tt.splat %c-1_i32 : i32 -> tensor<256xi32>
        %100 = arith.addi %98, %99 : tensor<256xi32>
        %101 = tt.splat %c10_i32 : i32 -> tensor<256xi32>
        %102 = arith.addi %98, %101 : tensor<256xi32>
        %103 = arith.muli %97, %70 : tensor<256xi32>
        %104 = scf.for %arg14 = %c0 to %c3 step %c1 iter_args(%arg15 = %arg13) -> (tensor<256xf32>) {
          %105 = tt.splat %arg14 : index -> tensor<256xindex>
          %106 = arith.addi %84, %105 : tensor<256xindex>
          %107 = arith.cmpi slt, %106, %83 : tensor<256xindex>
          %108 = arith.andi %96, %107 : tensor<256xi1>
          %109 = arith.index_cast %106 : tensor<256xindex> to tensor<256xi32>
          %110 = arith.muli %109, %54 : tensor<256xi32>
          %111 = arith.addi %110, %99 : tensor<256xi32>
          %112 = arith.minsi %102, %43 : tensor<256xi32>
          %113 = arith.addi %110, %101 : tensor<256xi32>
          %114 = arith.minsi %113, %38 : tensor<256xi32>
          %115 = arith.maxsi %100, %57 : tensor<256xi32>
          %116 = arith.maxsi %111, %57 : tensor<256xi32>
          %117 = arith.subi %112, %115 : tensor<256xi32>
          %118 = arith.subi %114, %116 : tensor<256xi32>
          %119 = arith.muli %117, %118 : tensor<256xi32>
          %120 = arith.addi %103, %109 : tensor<256xi32>
          %121 = arith.index_cast %120 : tensor<256xi32> to tensor<256xindex>
          %122 = arith.addi %121, %80 : tensor<256xindex>
          %123 = arith.sitofp %119 : tensor<256xi32> to tensor<256xf32>
          %124 = tt.splat %cst_0 : f32 -> tensor<256xf32>
          %125 = arith.divf %124, %123 : tensor<256xf32>
          %126 = tt.addptr %arg2, %122 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
          %127 = tt.load %126 mask %108 : tensor<256xi1> : tensor<256x!tt.ptr<f32>> -> tensor<256xf32>
          %128 = arith.mulf %125, %127 : tensor<256xf32>
          %129 = arith.addf %arg15, %128 : tensor<256xf32>
          %130 = arith.select %108, %129, %arg15 : tensor<256xi1>, tensor<256xf32>
          scf.yield %130 : tensor<256xf32>
        }
        scf.yield %104 : tensor<256xf32>
      }
      %86 = arith.muli %1, %c256 : index
      %87 = tt.splat %86 : index -> tensor<256xindex>
      %88 = arith.addi %13, %87 : tensor<256xindex>
      %89 = arith.muli %arg10, %22 : index
      %90 = tt.splat %89 : index -> tensor<256xindex>
      %91 = arith.addi %88, %90 : tensor<256xindex>
      %92 = tt.addptr %arg3, %91 : !tt.ptr<f32>, tensor<256xindex> -> tensor<256x!tt.ptr<f32>>
      tt.store %92, %85 mask %33 : tensor<256xi1> : tensor<256x!tt.ptr<f32>>, tensor<256xf32>
      affine.yield %85 : tensor<256xf32>
    }
    return
  }
}
