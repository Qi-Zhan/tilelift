import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hgemm_naive_f16(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 32
    v1 = 31
    v2 = arg4 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = arg3 + v1
    v5 = T.truncdiv(v4, v0)
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=1024) as (block_x, block_y):
        v8 = 5
        v9 = 31
        v10 = 32
        v11 = 0.0
        v12 = block_x
        v13 = block_y
        v14 = T.cast(arg5, T.int32)
        v16 = T.cast(v12, T.int32)
        v17 = v16 * v10
        v19 = T.cast(v13, T.int32)
        v20 = v19 * v10
        v21 = T.cast(arg4, T.int32)
        # v22 = ptr(arg2, _19)
        v25 = T.alloc_fragment((1024,), T.float32)
        for i0 in T.Parallel(1024):
            v25[i0] = (0.0)
        for v24 in T.serial(0, v14):
            v26 = T.cast(arg3, T.int32)
            # v27 = ptr(arg0, _37)
            v28 = v24 * v21
            # v29 = ptr(arg1, _44)
            for i0 in T.Parallel(1024):
                v25[i0] = (T.if_then_else((((((0 + i0) >> (5)) + (v20)) < (v26)) & ((((0 + i0) & (31)) + (v17)) < (v21))), (v25[i0] + ((T.cast((T.if_then_else((((((0 + i0) >> (5)) + (v20)) < (v26)) & ((((0 + i0) & (31)) + (v17)) < (v21))), arg0[((v24) + ((((0 + i0) >> (5)) + (v20)) * (v14)))], 0)), T.float32)) * (T.cast((T.if_then_else((((((0 + i0) >> (5)) + (v20)) < (v26)) & ((((0 + i0) & (31)) + (v17)) < (v21))), arg1[(((v28) + ((0 + i0) & (31))) + (v17))], 0)), T.float32)))), v25[i0]))
        v30 = T.cast(arg3, T.int32)
        for i0 in T.Parallel(1024):
            if (((((0 + i0) >> (5)) + (v20)) < (v30)) & ((((0 + i0) & (31)) + (v17)) < (v21))):
                arg2[((((0 + i0) & (31)) + (v17)) + ((((0 + i0) >> (5)) + (v20)) * (v21)))] = (T.cast(v25[i0], T.float16))

_compiled_launch_hgemm_naive_f16 = None
def run(*args):
    global _compiled_launch_hgemm_naive_f16
    if _compiled_launch_hgemm_naive_f16 is None:
        _compiled_launch_hgemm_naive_f16 = tilelang.compile(launch_hgemm_naive_f16, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hgemm_naive_f16(*args)

