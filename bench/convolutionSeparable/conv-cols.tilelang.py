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
    v2 = arg3 // v0
    v3 = arg4 // v1
    v4 = v3 // v1
    v5 = T.cast(v2, T.int32)
    v6 = T.cast(v4, T.int32)
    with T.Kernel(v5, v6, threads=128) as (block_x, block_y):
        v7 = 4
        v8 = 15
        v9 = 7
        v10 = 3
        v11 = 72
        v12 = 81
        v13 = -8
        v14 = 64
        v15 = 16
        v16 = 8
        v17 = 0.0
        v18 = block_x
        v19 = block_y
        v20 = T.alloc_shared((1296,), T.float32)
        for v21 in T.serial(1, 9):
            v25 = v21 * v16
            # v26 = ptr(v20, _57)
            v27 = T.cast(arg3, T.int32)
            v28 = v21 * v27
            v29 = v28 * v16
            v30 = T.cast(v18, T.int32)
            v31 = v30 * v15
            v32 = T.cast(v19, T.int32)
            v33 = v32 * v14
            # v35 = ptr(arg1, _76)
            for i0 in T.Parallel(128):
                v20[((((0 + i0) >> (3)) * (81)) + (((0 + i0) & (7)) + (v25)))] = (arg1[((((v29) + ((0 + i0) >> (3))) + (v31)) + (((((0 + i0) & (7)) + (v33)) + (-8)) * (v27)))])
        # v39 = ptr(v20, _10)
        v40 = T.cast(v19, T.int32)
        v41 = T.cast(v18, T.int32)
        v42 = v41 * v15
        v43 = v40 * v14
        v45 = T.cast(arg3, T.int32)
        # v46 = ptr(arg1, _27)
        for i0 in T.Parallel(128):
            v20[((((0 + i0) >> (3)) * (81)) + ((0 + i0) & (7)))] = (T.if_then_else((((0 + i0) & (7)) + (v40) * 64 - 8 >= 0), (T.if_then_else((((0 + i0) & (7)) + (v40) * 64 - 8 >= 0), arg1[((((0 + i0) >> (3)) + (v42)) + (((((0 + i0) & (7)) + (v43)) + (-8)) * (v45)))], 0)), (0.0)))
        # v49 = ptr(v20, _34)
        v50 = T.cast(arg4, T.int32)
        v51 = v45 * v11
        # v52 = ptr(arg1, _43)
        for i0 in T.Parallel(128):
            v20[((((0 + i0) >> (3)) * (81)) + (((0 + i0) & (7)) + (72)))] = (T.if_then_else((-((0 + i0) & (7)) - (v40) * 64 + (v50) - 65 >= 0), (T.if_then_else((-((0 + i0) & (7)) - (v40) * 64 + (v50) - 65 >= 0), arg1[(((((0 + i0) >> (3)) + (v51)) + (v42)) + (((((0 + i0) & (7)) + (v43)) + (-8)) * (v45)))], 0)), (0.0)))
        for v53 in T.serial(1, 9):
            v54 = v53 * v45
            v55 = v54 * v16
            # v58 = ptr(arg0, _59)
            v60 = T.alloc_fragment((128,), T.float32)
            for i0 in T.Parallel(128):
                v60[i0] = (0.0)
            for v59 in T.serial(-8, 9):
                v61 = v16 - v59
                # v62 = ptr(arg2, v61)
                v63 = T.alloc_fragment((), T.float32)
                v63 = arg2[v61]
                v64 = v53 * v16
                # v65 = ptr(v20, _72)
                for i0 in T.Parallel(128):
                    v60[i0] = (v60[i0] + ((v63) * (v20[((((0 + i0) & (15)) * (81)) + ((((0 + i0) >> (4)) + (v59)) + (v64)))])))
            for i0 in T.Parallel(128):
                arg0[((((v55) + ((0 + i0) & (15))) + (v42)) + (((((0 + i0) >> (4)) + (v43)) + (-8)) * (v45)))] = v60[i0]

_compiled_launch_hecbench_master_convolution_separable_cols_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution_separable_cols_f32
    if _compiled_launch_hecbench_master_convolution_separable_cols_f32 is None:
        _compiled_launch_hecbench_master_convolution_separable_cols_f32 = tilelang.compile(launch_hecbench_master_convolution_separable_cols_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution_separable_cols_f32(*args)

