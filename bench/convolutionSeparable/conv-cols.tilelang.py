import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_convolution_separable_cols_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 16
    v1 = 8
    v2 = T.truncdiv(arg3, v0)
    v3 = T.truncdiv(arg4, v1)
    v4 = T.truncdiv(v3, v1)
    v5 = T.cast(v2, T.int32)
    v6 = T.cast(v4, T.int32)
    with T.Kernel(v5, v6, threads=128) as (block_x, block_y):
        v7 = 4
        v8 = 15
        v9 = 3
        v10 = 7
        v11 = 72
        v12 = -65
        v13 = 0
        v14 = 81
        v15 = -8
        v16 = 64
        v17 = 16
        v18 = 8
        v19 = 0.0
        v20 = block_x
        v21 = block_y
        v22 = T.alloc_shared((1296,), T.float32)
        for v23 in T.serial(1, 9):
            v27 = v23 * v18
            # v28 = ptr(v22, _57)
            v29 = T.cast(arg3, T.int32)
            v30 = v23 * v29
            v31 = v30 * v18
            v32 = T.cast(v20, T.int32)
            v33 = v32 * v17
            v34 = T.cast(v21, T.int32)
            v35 = v34 * v16
            # v37 = ptr(arg1, _76)
            for i0 in T.Parallel(128):
                v22[((((0 + i0) & (7)) + (((0 + i0) >> (3)) * (81))) + (v27))] = (arg1[((((v31) + ((0 + i0) >> (3))) + (v33)) + (((((0 + i0) & (7)) + (v35)) + (-8)) * (v29)))])
        # v41 = ptr(v22, _10)
        v43 = T.cast(v21, T.int32)
        v44 = v43 * v16
        v46 = T.cast(v20, T.int32)
        v47 = v46 * v17
        v48 = T.cast(arg3, T.int32)
        # v49 = ptr(arg1, _27)
        for i0 in T.Parallel(128):
            v22[(((0 + i0) & (7)) + (((0 + i0) >> (3)) * (81)))] = (T.if_then_else(((0) <= ((((0 + i0) & (7)) + (v44)) + (-8))), (T.if_then_else(((0) <= ((((0 + i0) & (7)) + (v44)) + (-8))), arg1[((((0 + i0) >> (3)) + (v47)) + (((((0 + i0) & (7)) + (v44)) + (-8)) * (v48)))], 0)), (0.0)))
        # v52 = ptr(v22, _33)
        v53 = T.cast(arg4, T.int32)
        v54 = v53 + v12
        v55 = v48 * v11
        # v56 = ptr(arg1, _43)
        for i0 in T.Parallel(128):
            v22[((((0 + i0) & (7)) + (((0 + i0) >> (3)) * (81))) + (72))] = (T.if_then_else(((((0 + i0) & (7)) + (v44)) <= (v54)), (T.if_then_else(((((0 + i0) & (7)) + (v44)) <= (v54)), arg1[(((((0 + i0) >> (3)) + (v55)) + (v47)) + (((((0 + i0) & (7)) + (v44)) + (-8)) * (v48)))], 0)), (0.0)))
        for v57 in T.serial(1, 9):
            v58 = v57 * v48
            v59 = v58 * v18
            # v62 = ptr(arg0, _59)
            v64 = T.alloc_fragment((128,), T.float32)
            for i0 in T.Parallel(128):
                v64[i0] = (0.0)
            for v63 in T.serial(-8, 9):
                v65 = v18 - v63
                # v66 = ptr(arg2, v65)
                v67 = arg2[v65]
                v68 = v57 * v18
                # v69 = ptr(v22, _72)
                for i0 in T.Parallel(128):
                    v64[i0] = (v64[i0] + ((v67) * (v22[((((((0 + i0) & (15)) * (81)) + ((0 + i0) >> (4))) + (v68)) + (v63))])))
            for i0 in T.Parallel(128):
                arg0[((((v59) + ((0 + i0) & (15))) + (v47)) + (((((0 + i0) >> (4)) + (v44)) + (-8)) * (v48)))] = v64[i0]

_compiled_launch_hecbench_master_convolution_separable_cols_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution_separable_cols_f32
    if _compiled_launch_hecbench_master_convolution_separable_cols_f32 is None:
        _compiled_launch_hecbench_master_convolution_separable_cols_f32 = tilelang.compile(launch_hecbench_master_convolution_separable_cols_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution_separable_cols_f32(*args)

