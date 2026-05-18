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
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 32
        v9 = 0.0
        v10 = block_x
        v11 = T.cast(v10, T.int32)
        v12 = block_y
        v13 = T.cast(v12, T.int32)
        v14 = T.cast(arg3, T.int32)
        v15 = T.cast(arg5, T.int32)
        v16 = T.cast(arg4, T.int32)
        v19 = T.alloc_fragment((32, 32), T.float32)
        for i0, i1 in T.Parallel(32, 32):
            v19[i0, i1] = (0.0)
        for v18 in T.serial(0, v15):
            v20 = v13 * v8
            # v21 = ptr(arg0, _35)
            v22 = v18 * v16
            v23 = v11 * v8
            # v24 = ptr(arg1, _43)
            for i0, i1 in T.Parallel(32, 32):
                v19[i0, i1] = (v19[i0, i1] + ((T.cast((T.if_then_else(((-(((0 + i1))) - (v13) * 32 + (v14) - 1 >= 0) and (-(((0 + i0))) - (v11) * 32 + (v16) - 1 >= 0)), arg0[((v18) + (((((0 + i1))) + (v20)) * (v15)))], 0)), T.float32)) * (T.cast((T.if_then_else(((-(((0 + i1))) - (v13) * 32 + (v14) - 1 >= 0) and (-(((0 + i0))) - (v11) * 32 + (v16) - 1 >= 0)), arg1[(((v22) + (((0 + i0)))) + (v23))], 0)), T.float32))))
        v25 = v11 * v8
        v26 = v13 * v8
        # v27 = ptr(arg2, _27)
        for i0, i1 in T.Parallel(32, 32):
            if ((-(((0 + i1))) - (v13) * 32 + (v14) - 1 >= 0) and (-(((0 + i0))) - (v11) * 32 + (v16) - 1 >= 0)):
                arg2[(((((0 + i0))) + (v25)) + (((((0 + i1))) + (v26)) * (v16)))] = (T.cast(v19[i0, i1], T.float16))

_compiled_launch_hgemm_naive_f16 = None
def run(*args):
    global _compiled_launch_hgemm_naive_f16
    if _compiled_launch_hgemm_naive_f16 is None:
        _compiled_launch_hgemm_naive_f16 = tilelang.compile(launch_hgemm_naive_f16, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hgemm_naive_f16(*args)

