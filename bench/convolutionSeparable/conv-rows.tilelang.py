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
        v8 = 8
        v9 = 160
        v10 = -16
        v11 = 4
        v12 = 128
        v13 = 16
        v14 = 0.0
        v15 = block_x
        v16 = T.cast(v15, T.int32)
        v17 = block_y
        v18 = T.cast(v17, T.int32)
        v19 = T.cast(arg3, T.int32)
        v20 = T.alloc_shared((640,), T.float32)
        for v21 in T.serial(1, 9):
            v22 = v21 * v13
            v23 = v16 * v12
            v24 = v18 * v11
            # v26 = ptr(arg1, _36)
            # v28 = ptr(v20, _42)
            for i0, i1 in T.Parallel(16, 4):
                v20[(((((0 + i1))) * (160)) + ((((0 + i0))) + (v22)))] = (arg1[(((((v22) + (((0 + i0)))) + (v23)) + (((((0 + i1))) + (v24)) * (v19))) + (-16))])
        v29 = v16 * v12
        v30 = v18 * v11
        for v34 in T.serial(1, 9):
            v36 = T.alloc_fragment((16, 4), T.float32)
            for i0, i1 in T.Parallel(16, 4):
                v36[i0, i1] = (0.0)
            for v35 in T.serial(-8, 9):
                v37 = v8 - v35
                # v38 = ptr(arg2, v37)
                v39 = T.alloc_fragment((), T.float32)
                v39 = arg2[v37]
                v40 = v34 * v13
                # v41 = ptr(v20, _39)
                for i0, i1 in T.Parallel(16, 4):
                    v36[i0, i1] = (v36[i0, i1] + ((v39) * (v20[(((((0 + i1))) * (160)) + (((((0 + i0))) + (v35)) + (v40)))])))
            v42 = v34 * v13
            # v43 = ptr(arg0, _29)
            for i0, i1 in T.Parallel(16, 4):
                arg0[(((((v42) + (((0 + i0)))) + (v29)) + (((((0 + i1))) + (v30)) * (v19))) + (-16))] = v36[i0, i1]

_compiled_launch_hecbench_master_convolution_separable_rows_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution_separable_rows_f32
    if _compiled_launch_hecbench_master_convolution_separable_rows_f32 is None:
        _compiled_launch_hecbench_master_convolution_separable_rows_f32 = tilelang.compile(launch_hecbench_master_convolution_separable_rows_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution_separable_rows_f32(*args)

