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
        v7 = 81
        v8 = -8
        v9 = 64
        v10 = 16
        v11 = 8
        v12 = 0.0
        v13 = block_x
        v14 = T.cast(v13, T.int32)
        v15 = block_y
        v16 = T.cast(v15, T.int32)
        v17 = T.cast(arg3, T.int32)
        v18 = T.alloc_shared((1296,), T.float32)
        for v19 in T.serial(1, 9):
            v20 = v19 * v17
            v21 = v20 * v11
            v22 = v14 * v10
            v23 = v16 * v9
            # v25 = ptr(arg1, _38)
            v26 = v19 * v11
            # v28 = ptr(v18, _46)
            for i0, i1 in T.Parallel(16, 8):
                v18[(((((0 + i0))) * (81)) + ((((0 + i1))) + (v26)))] = (arg1[((((v21) + (((0 + i0)))) + (v22)) + ((((((0 + i1))) + (v23)) + (-8)) * (v17)))])
        v29 = v14 * v10
        v30 = v16 * v9
        for v34 in T.serial(1, 9):
            v36 = T.alloc_fragment((16, 8), T.float32)
            for i0, i1 in T.Parallel(16, 8):
                v36[i0, i1] = (0.0)
            for v35 in T.serial(-8, 9):
                v37 = v11 - v35
                # v38 = ptr(arg2, v37)
                v39 = T.alloc_fragment((), T.float32)
                v39 = arg2[v37]
                v40 = v34 * v11
                # v41 = ptr(v18, _40)
                for i0, i1 in T.Parallel(16, 8):
                    v36[i0, i1] = (v36[i0, i1] + ((v39) * (v18[(((((0 + i0))) * (81)) + (((((0 + i1))) + (v35)) + (v40)))])))
            v42 = v34 * v17
            v43 = v42 * v11
            # v44 = ptr(arg0, _30)
            for i0, i1 in T.Parallel(16, 8):
                arg0[((((v43) + (((0 + i0)))) + (v29)) + ((((((0 + i1))) + (v30)) + (-8)) * (v17)))] = v36[i0, i1]

_compiled_launch_hecbench_master_convolution_separable_cols_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution_separable_cols_f32
    if _compiled_launch_hecbench_master_convolution_separable_cols_f32 is None:
        _compiled_launch_hecbench_master_convolution_separable_cols_f32 = tilelang.compile(launch_hecbench_master_convolution_separable_cols_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution_separable_cols_f32(*args)

