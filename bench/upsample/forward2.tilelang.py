import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_upsample_forward2(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32, arg4: T.int32, arg5: T.int32):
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
        v10 = 64
        v11 = 4
        v12 = 32
        v13 = 2
        v14 = 16
        v15 = block_x
        v16 = T.cast(v15, T.int32)
        v17 = block_y
        v18 = T.cast(v17, T.int32)
        v19 = block_z
        v20 = T.cast(v19, T.int32)
        v21 = T.cast(arg4, T.int32)
        v22 = T.cast(arg5, T.int32)
        v23 = v16 * v14
        v24 = v18 * v14
        v25 = v20 * v21
        v26 = v25 * v22
        # v27 = ptr(arg1, _29)
        v29 = v16 * v12
        v31 = v18 * v10
        v32 = v26 * v11
        v33 = T.alloc_fragment((16, 16, 2), T.float32)
        for i0, i1, i2 in T.Parallel(16, 16, 2):
            v33[i0, i1, i2] = ((T.if_then_else(((((((0 + i0))) + (v23)) < (v22)) & (((((0 + i1))) + (v24)) < (v21))), arg1[((((((0 + i0))) + (v23)) + (((((0 + i1))) + (v24)) * (v22))) + (v26))], 0)))
        # v34 = ptr(arg0, _55)
        for i0, i1, i2 in T.Parallel(16, 16, 2):
            if ((((((((0 + i0))) + (v23)) < (v22)) & (((((0 + i1))) + (v24)) < (v21))))):
                arg0[((((((((((0 + i0))) * (2)) + (v29)) + ((((((0 + i1))) * (4)) + (v31)) * (v22))) + (v32)))) + ((((0 + i2)))))] = v33[i0, i1, i2]
        v35 = v22 * v13
        # v36 = ptr(arg0, _67)
        for i0, i1, i2 in T.Parallel(16, 16, 2):
            if ((((((((0 + i0))) + (v23)) < (v22)) & (((((0 + i1))) + (v24)) < (v21))))):
                arg0[(((((((((((0 + i0))) * (2)) + (v35)) + (v29)) + ((((((0 + i1))) * (4)) + (v31)) * (v22))) + (v32)))) + ((((0 + i2)))))] = v33[i0, i1, i2]

_compiled_launch_hecbench_master_upsample_forward2 = None
def run(*args):
    global _compiled_launch_hecbench_master_upsample_forward2
    if _compiled_launch_hecbench_master_upsample_forward2 is None:
        _compiled_launch_hecbench_master_upsample_forward2 = tilelang.compile(launch_hecbench_master_upsample_forward2, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_upsample_forward2(*args)

