import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_upsample_backward2(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 15
    v1 = 16
    v2 = arg5 + v0
    v3 = T.truncdiv(v2, v1)
    v4 = arg4 + v0
    v5 = T.truncdiv(v4, v1)
    v6 = arg2 * arg3
    v7 = T.cast(v3, T.int32)
    v8 = T.cast(v5, T.int32)
    v9 = T.cast(v6, T.int32)
    with T.Kernel(v7, v8, v9, threads=128) as (block_x, block_y, block_z):
        v10 = 15
        v11 = 1
        v12 = 64
        v13 = 4
        v14 = 32
        v15 = 2
        v16 = 16
        v17 = block_x
        v18 = block_y
        v19 = block_z
        v21 = T.cast(v17, T.int32)
        v22 = v21 * v16
        v24 = T.cast(v18, T.int32)
        v25 = v24 * v16
        v26 = T.cast(arg5, T.int32)
        v27 = T.cast(v19, T.int32)
        v28 = T.cast(arg4, T.int32)
        v29 = v27 * v28
        v30 = v29 * v26
        # v31 = ptr(arg0, _25)
        v33 = v21 * v14
        v34 = v24 * v12
        v35 = v30 * v13
        # v36 = ptr(arg1, _40)
        # v38 = ptr(arg1, _48)
        v39 = v26 * v15
        # v40 = ptr(arg1, _57)
        # v41 = ptr(arg1, _61)
        for i0 in T.Parallel(256):
            if (((((0 + i0) & (15)) + (v22)) < (v26)) & ((((0 + i0) >> (4)) + (v25)) < (v28))):
                arg0[(((((0 + i0) & (15)) + (v22)) + ((((0 + i0) >> (4)) + (v25)) * (v26))) + (v30))] = ((((T.if_then_else((((((0 + i0) & (15)) + (v22)) < (v26)) & ((((0 + i0) >> (4)) + (v25)) < (v28))), arg1[((((((0 + i0) & (15)) * (2)) + (v33)) + (((((0 + i0) >> (4)) * (4)) + (v34)) * (v26))) + (v35))], 0)) + (T.if_then_else((((((0 + i0) & (15)) + (v22)) < (v26)) & ((((0 + i0) >> (4)) + (v25)) < (v28))), arg1[(((((((0 + i0) & (15)) * (2)) + (v33)) + (((((0 + i0) >> (4)) * (4)) + (v34)) * (v26))) + (v35)) + (1))], 0))) + (T.if_then_else((((((0 + i0) & (15)) + (v22)) < (v26)) & ((((0 + i0) >> (4)) + (v25)) < (v28))), arg1[(((((((0 + i0) & (15)) * (2)) + (v39)) + (v33)) + (((((0 + i0) >> (4)) * (4)) + (v34)) * (v26))) + (v35))], 0))) + (T.if_then_else((((((0 + i0) & (15)) + (v22)) < (v26)) & ((((0 + i0) >> (4)) + (v25)) < (v28))), arg1[((((((((0 + i0) & (15)) * (2)) + (v39)) + (v33)) + (((((0 + i0) >> (4)) * (4)) + (v34)) * (v26))) + (v35)) + (1))], 0)))

_compiled_launch_hecbench_master_upsample_backward2 = None
def run(*args):
    global _compiled_launch_hecbench_master_upsample_backward2
    if _compiled_launch_hecbench_master_upsample_backward2 is None:
        _compiled_launch_hecbench_master_upsample_backward2 = tilelang.compile(launch_hecbench_master_upsample_backward2, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_upsample_backward2(*args)

