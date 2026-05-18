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
        v10 = 160
        v11 = -16
        v12 = 4
        v13 = 128
        v14 = 16
        v15 = 0.0
        v16 = block_x
        v17 = block_y
        v18 = T.alloc_shared((640,), T.float32)
        for v19 in T.serial(1, 9):
            v23 = v19 * v14
            # v24 = ptr(v18, _13)
            v25 = T.cast(v16, T.int32)
            v26 = v25 * v13
            v27 = T.cast(v17, T.int32)
            v28 = v27 * v12
            v29 = T.cast(arg3, T.int32)
            # v31 = ptr(arg1, _29)
            for i0 in T.Parallel(64):
                v18[((((0 + i0) >> (4)) * (160)) + (((0 + i0) & (15)) + (v23)))] = (arg1[(((((v23) + ((0 + i0) & (15))) + (v26)) + ((((0 + i0) >> (4)) + (v28)) * (v29))) + (-16))])
        for v32 in T.serial(1, 9):
            v33 = v32 * v14
            v35 = T.cast(v16, T.int32)
            v36 = v35 * v13
            v38 = T.cast(v17, T.int32)
            v39 = v38 * v12
            v40 = T.cast(arg3, T.int32)
            # v42 = ptr(arg0, _24)
            v45 = T.alloc_fragment((64,), T.float32)
            for i0 in T.Parallel(64):
                v45[i0] = (0.0)
            for v44 in T.serial(-8, 9):
                v46 = v9 - v44
                # v47 = ptr(arg2, v46)
                v48 = T.alloc_fragment((), T.float32)
                v48 = arg2[v46]
                # v50 = ptr(v18, _37)
                for i0 in T.Parallel(64):
                    v45[i0] = (v45[i0] + ((v48) * (v18[((((0 + i0) >> (4)) * (160)) + ((((0 + i0) & (15)) + (v44)) + (v33)))])))
            for i0 in T.Parallel(64):
                arg0[(((((v33) + ((0 + i0) & (15))) + (v36)) + ((((0 + i0) >> (4)) + (v39)) * (v40))) + (-16))] = v45[i0]

_compiled_launch_hecbench_master_convolution_separable_rows_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution_separable_rows_f32
    if _compiled_launch_hecbench_master_convolution_separable_rows_f32 is None:
        _compiled_launch_hecbench_master_convolution_separable_rows_f32 = tilelang.compile(launch_hecbench_master_convolution_separable_rows_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution_separable_rows_f32(*args)

