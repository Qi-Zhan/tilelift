import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 127
    v1 = 128
    v2 = arg4 + v0
    v3 = T.truncdiv(v2, v1)
    v4 = arg3 + v0
    v5 = T.truncdiv(v4, v1)
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 128
        v9 = 16
        v10 = 16
        v11 = 15
        v12 = 0.0
        v13 = block_x
        v14 = block_y
        v15 = T.cast(v13, T.int32)
        v16 = T.cast(v14, T.int32)
        v17 = T.cast(arg4, T.int32)
        v18 = T.cast(arg5, T.int32)
        v20 = arg5 + v11
        v21 = T.truncdiv(v20, v10)
        v22 = T.cast(v21, T.int32)
        v24 = T.alloc_fragment((128, 128), T.float32)
        for i0, i1 in T.Parallel(128, 128):
            v24[i0, i1] = (0.0)
        for v23 in T.serial(0, v22):
            v25 = v23 * v9
            v26 = v16 * v8
            v27 = v15 * v8
            # v28 = ptr(arg0, _45)
            v29 = T.alloc_fragment((128, 16), T.float32)
            T.copy(T.Tensor((T.ceildiv(D0_0, v18), v18), T.float32, arg0.data)[((((v26 * v18) + v25)) // v18):((((v26 * v18) + v25)) // v18) + 128, ((((v26 * v18) + v25)) % v18):((((v26 * v18) + v25)) % v18) + 16], v29)
            # v30 = ptr(arg1, _52)
            v31 = T.alloc_fragment((16, 128), T.float32)
            T.copy(T.Tensor((T.ceildiv(D1_0, v17), v17), T.float32, arg1.data)[((((v25 * v17) + v27)) // v17):((((v25 * v17) + v27)) // v17) + 16, ((((v25 * v17) + v27)) % v17):((((v25 * v17) + v27)) % v17) + 128], v31)
            v32 = T.alloc_fragment((128, 128), T.float32)
            for i0, i1 in T.Parallel(128, 128):
                v32[i0, i1] = v24[i0, i1]
            T.gemm(v29, v31, v32, clear_accum=False)
            for i0, i1 in T.Parallel(128, 128):
                v24[i0, i1] = v32[i0, i1]
        v33 = v16 * v8
        v34 = v15 * v8
        # v35 = ptr(arg2, _24)
        T.copy(v24, T.Tensor((T.ceildiv(D2_0, v17), v17), T.float32, arg2.data)[((((v33 * v17) + v34)) // v17):((((v33 * v17) + v34)) // v17) + 128, ((((v33 * v17) + v34)) % v17):((((v33 * v17) + v34)) % v17) + 128])

_compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async = None
def run(*args):
    global _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async
    if _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async is None:
        _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async = tilelang.compile(launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async(*args)

