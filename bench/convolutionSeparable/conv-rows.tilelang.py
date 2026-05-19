import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_convolution_separable_rows_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 16
    v1 = 4
    v2 = 8
    v3 = arg3 // v2
    v4 = v3 // v0
    v5 = arg4 // v1
    v6 = T.cast(v4, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 15
        v9 = 8
        v10 = 144
        v11 = 160
        v12 = -16
        v13 = 4
        v14 = 128
        v15 = 16
        v16 = 0.0
        v17 = block_x
        v18 = block_y
        v19 = T.alloc_shared((640,), T.float32)
        for v20 in T.serial(1, 9):
            v24 = v20 * v15
            # v25 = ptr(v19, _52)
            v26 = T.cast(v17, T.int32)
            v27 = v26 * v14
            v28 = T.cast(v18, T.int32)
            v29 = v28 * v13
            v30 = T.cast(arg3, T.int32)
            # v32 = ptr(arg1, _68)
            for i0 in T.Parallel(64):
                v19[((((0 + i0) >> (4)) * (160)) + (((0 + i0) & (15)) + (v24)))] = (arg1[(((((v24) + ((0 + i0) & (15))) + (v27)) + ((((0 + i0) >> (4)) + (v29)) * (v30))) + (-16))])
        # v36 = ptr(v19, _10)
        v37 = T.cast(v17, T.int32)
        v38 = v37 * v14
        v39 = T.cast(v18, T.int32)
        v40 = v39 * v13
        v41 = T.cast(arg3, T.int32)
        # v43 = ptr(arg1, _27)
        for i0 in T.Parallel(64):
            v19[((((0 + i0) >> (4)) * (160)) + ((0 + i0) & (15)))] = (T.if_then_else((((0 + i0) & (15)) + (v37) * 128 - 16 >= 0), (T.if_then_else((((0 + i0) & (15)) + (v37) * 128 - 16 >= 0), arg1[(((((0 + i0) & (15)) + (v38)) + ((((0 + i0) >> (4)) + (v40)) * (v41))) + (-16))], 0)), (0.0)))
        # v46 = ptr(v19, _34)
        # v48 = ptr(arg1, _38)
        for i0 in T.Parallel(64):
            v19[((((0 + i0) >> (4)) * (160)) + (((0 + i0) & (15)) + (144)))] = (T.if_then_else((-((0 + i0) & (15)) - (v37) * 128 + (v41) - 129 >= 0), (T.if_then_else((-((0 + i0) & (15)) - (v37) * 128 + (v41) - 129 >= 0), arg1[(((((0 + i0) & (15)) + (v38)) + ((((0 + i0) >> (4)) + (v40)) * (v41))) + (128))], 0)), (0.0)))
        for v49 in T.serial(1, 9):
            v50 = v49 * v15
            # v51 = ptr(arg0, _47)
            v53 = T.alloc_fragment((64,), T.float32)
            for i0 in T.Parallel(64):
                v53[i0] = (0.0)
            for v52 in T.serial(-8, 9):
                v54 = v9 - v52
                # v55 = ptr(arg2, v54)
                v56 = T.alloc_fragment((), T.float32)
                v56 = arg2[v54]
                # v57 = ptr(v19, _57)
                for i0 in T.Parallel(64):
                    v53[i0] = (v53[i0] + ((v56) * (v19[((((0 + i0) >> (4)) * (160)) + ((((0 + i0) & (15)) + (v52)) + (v50)))])))
            for i0 in T.Parallel(64):
                arg0[(((((v50) + ((0 + i0) & (15))) + (v38)) + ((((0 + i0) >> (4)) + (v40)) * (v41))) + (-16))] = v53[i0]

_compiled_launch_hecbench_master_convolution_separable_rows_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution_separable_rows_f32
    if _compiled_launch_hecbench_master_convolution_separable_rows_f32 is None:
        _compiled_launch_hecbench_master_convolution_separable_rows_f32 = tilelang.compile(launch_hecbench_master_convolution_separable_rows_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution_separable_rows_f32(*args)

