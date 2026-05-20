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
    v3 = T.truncdiv(arg3, v2)
    v4 = T.truncdiv(v3, v0)
    v5 = T.truncdiv(arg4, v1)
    v6 = T.cast(v4, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 15
        v9 = 8
        v10 = 144
        v11 = -129
        v12 = 0
        v13 = 160
        v14 = -16
        v15 = 4
        v16 = 128
        v17 = 16
        v18 = 0.0
        v19 = block_x
        v20 = block_y
        v21 = T.alloc_shared((640,), T.float32)
        for v22 in T.serial(1, 9):
            v26 = v22 * v17
            # v27 = ptr(v21, _54)
            v28 = T.cast(v19, T.int32)
            v29 = v28 * v16
            v30 = T.cast(v20, T.int32)
            v31 = v30 * v15
            v32 = T.cast(arg3, T.int32)
            # v34 = ptr(arg1, _70)
            for i0 in T.Parallel(64):
                v21[((((0 + i0) & (15)) + (((0 + i0) >> (4)) * (160))) + (v26))] = (arg1[(((((v26) + ((0 + i0) & (15))) + (v29)) + ((((0 + i0) >> (4)) + (v31)) * (v32))) + (-16))])
        # v38 = ptr(v21, _10)
        v40 = T.cast(v19, T.int32)
        v41 = v40 * v16
        v43 = T.cast(v20, T.int32)
        v44 = v43 * v15
        v45 = T.cast(arg3, T.int32)
        # v46 = ptr(arg1, _28)
        for i0 in T.Parallel(64):
            v21[(((0 + i0) & (15)) + (((0 + i0) >> (4)) * (160)))] = (T.if_then_else(((0) <= ((((0 + i0) & (15)) + (v41)) + (-16))), (T.if_then_else(((0) <= ((((0 + i0) & (15)) + (v41)) + (-16))), arg1[(((((0 + i0) & (15)) + (v41)) + ((((0 + i0) >> (4)) + (v44)) * (v45))) + (-16))], 0)), (0.0)))
        # v49 = ptr(v21, _34)
        v50 = v45 + v11
        # v52 = ptr(arg1, _40)
        for i0 in T.Parallel(64):
            v21[((((0 + i0) & (15)) + (((0 + i0) >> (4)) * (160))) + (144))] = (T.if_then_else(((((0 + i0) & (15)) + (v41)) <= (v50)), (T.if_then_else(((((0 + i0) & (15)) + (v41)) <= (v50)), arg1[(((((0 + i0) & (15)) + (v41)) + ((((0 + i0) >> (4)) + (v44)) * (v45))) + (128))], 0)), (0.0)))
        for v53 in T.serial(1, 9):
            v54 = v53 * v17
            # v55 = ptr(arg0, _49)
            v57 = T.alloc_fragment((64,), T.float32)
            for i0 in T.Parallel(64):
                v57[i0] = (0.0)
            for v56 in T.serial(-8, 9):
                v58 = v9 - v56
                # v59 = ptr(arg2, v58)
                v60 = arg2[v58]
                # v61 = ptr(v21, _58)
                for i0 in T.Parallel(64):
                    v57[i0] = (v57[i0] + ((v60) * (v21[(((((0 + i0) & (15)) + (((0 + i0) >> (4)) * (160))) + (v54)) + (v56))])))
            for i0 in T.Parallel(64):
                arg0[(((((v54) + ((0 + i0) & (15))) + (v41)) + ((((0 + i0) >> (4)) + (v44)) * (v45))) + (-16))] = v57[i0]

_compiled_launch_hecbench_master_convolution_separable_rows_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution_separable_rows_f32
    if _compiled_launch_hecbench_master_convolution_separable_rows_f32 is None:
        _compiled_launch_hecbench_master_convolution_separable_rows_f32 = tilelang.compile(launch_hecbench_master_convolution_separable_rows_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution_separable_rows_f32(*args)

