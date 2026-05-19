import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hgemm_sliced_k_f16(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 32
    v1 = 31
    v2 = arg4 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = arg3 + v1
    v5 = T.truncdiv(v4, v0)
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 0.0
        v9 = -32
        v10 = 32
        v11 = 31
        v12 = 32
        v13 = block_x
        v14 = T.cast(v13, T.int32)
        v15 = block_y
        v16 = T.cast(v15, T.int32)
        v17 = T.cast(arg4, T.int32)
        v18 = arg5 + v11
        v19 = T.truncdiv(v18, v12)
        v20 = T.cast(v19, T.int32)
        v24 = T.alloc_fragment((32, 32), T.float32)
        for i0, i1 in T.Parallel(32, 32):
            v24[i0, i1] = (0.0)
        for v23 in T.serial(0, v20):
            # v25 = ptr(arg1, _40)
            v26 = T.alloc_fragment((32, 32), T.float16)
            for i0, i1 in T.Parallel(32, 32):
                v26[i0, i1] = arg1[(((((0 + i0))) + ((v14) * (32))) + (((((0 + i1))) + ((v23) * (32))) * (v17)))]
            v27 = T.cast(arg5, T.int32)
            # v28 = ptr(arg0, _50)
            v29 = T.alloc_fragment((32, 32), T.float16)
            for i0, i1 in T.Parallel(32, 32):
                v29[i0, i1] = arg0[(((((0 + i0))) + ((v23) * (32))) + (((((0 + i1))) + ((v16) * (32))) * (v27)))]
            v30 = T.alloc_fragment((32, 32), T.float32)
            for i0, i1 in T.Parallel(32, 32):
                v30[i0, i1] = v24[i0, i1]
            T.gemm(v26, v29, v30, clear_accum=False)
            for i0, i1 in T.Parallel(32, 32):
                v24[i0, i1] = v30[i0, i1]
        v31 = v14 * v10
        v33 = v16 * v10
        # v34 = ptr(arg2, _30)
        for i0, i1 in T.Parallel(32, 32):
            arg2[((((((0 + i0))) + (v31)) + ((T.truncdiv((((0 + i0))), (32))) * (-32))) + ((((((0 + i1))) + (v33)) + (T.truncdiv((((0 + i0))), (32)))) * (v17)))] = (T.cast(v24[i0, i1], T.float16))

_compiled_launch_hgemm_sliced_k_f16 = None
def run(*args):
    global _compiled_launch_hgemm_sliced_k_f16
    if _compiled_launch_hgemm_sliced_k_f16 is None:
        _compiled_launch_hgemm_sliced_k_f16 = tilelang.compile(launch_hgemm_sliced_k_f16, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hgemm_sliced_k_f16(*args)

