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
        v11 = 81
        v12 = -8
        v13 = 64
        v14 = 16
        v15 = 8
        v16 = 0.0
        v17 = block_x
        v18 = block_y
        v19 = T.alloc_shared((1296,), T.float32)
        for v20 in T.serial(1, 9):
            v24 = v20 * v15
            # v25 = ptr(v19, _13)
            v26 = T.cast(arg3, T.int32)
            v27 = v20 * v26
            v28 = v27 * v15
            v29 = T.cast(v17, T.int32)
            v30 = v29 * v14
            v31 = T.cast(v18, T.int32)
            v32 = v31 * v13
            # v34 = ptr(arg1, _32)
            for i0 in T.Parallel(128):
                v19[((((0 + i0) >> (3)) * (81)) + (((0 + i0) & (7)) + (v24)))] = (arg1[((((v28) + ((0 + i0) >> (3))) + (v30)) + (((((0 + i0) & (7)) + (v32)) + (-8)) * (v26)))])
        for v35 in T.serial(1, 9):
            v36 = T.cast(arg3, T.int32)
            v37 = v35 * v36
            v38 = v37 * v15
            v40 = T.cast(v17, T.int32)
            v41 = v40 * v14
            v43 = T.cast(v18, T.int32)
            v44 = v43 * v13
            # v46 = ptr(arg0, _25)
            v49 = T.alloc_fragment((128,), T.float32)
            for i0 in T.Parallel(128):
                v49[i0] = (0.0)
            for v48 in T.serial(-8, 9):
                v50 = v15 - v48
                # v51 = ptr(arg2, v50)
                v52 = T.alloc_fragment((), T.float32)
                v52 = arg2[v50]
                v54 = v35 * v15
                # v55 = ptr(v19, _40)
                for i0 in T.Parallel(128):
                    v49[i0] = (v49[i0] + ((v52) * (v19[((((0 + i0) & (15)) * (81)) + ((((0 + i0) >> (4)) + (v48)) + (v54)))])))
            for i0 in T.Parallel(128):
                arg0[((((v38) + ((0 + i0) & (15))) + (v41)) + (((((0 + i0) >> (4)) + (v44)) + (-8)) * (v36)))] = v49[i0]

_compiled_launch_hecbench_master_convolution_separable_cols_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution_separable_cols_f32
    if _compiled_launch_hecbench_master_convolution_separable_cols_f32 is None:
        _compiled_launch_hecbench_master_convolution_separable_cols_f32 = tilelang.compile(launch_hecbench_master_convolution_separable_cols_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution_separable_cols_f32(*args)

