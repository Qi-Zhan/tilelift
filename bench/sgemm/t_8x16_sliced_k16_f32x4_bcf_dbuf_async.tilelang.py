import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 127
    v1 = 255
    v2 = 256
    v3 = 128
    v4 = arg4 + v1
    v5 = T.truncdiv(v4, v2)
    v6 = arg3 + v0
    v7 = T.truncdiv(v6, v3)
    v8 = T.cast(v5, T.int32)
    v9 = T.cast(v7, T.int32)
    with T.Kernel(v8, v9, threads=128) as (block_x, block_y):
        v10 = 256
        v11 = 128
        v12 = 16
        v13 = 16
        v14 = 15
        v15 = 0.0
        v16 = block_x
        v17 = block_y
        v18 = T.cast(v16, T.int32)
        v19 = T.cast(v17, T.int32)
        v20 = T.cast(arg4, T.int32)
        v21 = T.cast(arg5, T.int32)
        v23 = arg5 + v14
        v24 = T.truncdiv(v23, v13)
        v25 = T.cast(v24, T.int32)
        v27 = T.alloc_fragment((128, 256), T.float32)
        for i0, i1 in T.Parallel(128, 256):
            v27[i0, i1] = (0.0)
        for v26 in T.serial(0, v25):
            v28 = v26 * v12
            v29 = v19 * v11
            v30 = v18 * v10
            # v31 = ptr(arg0, _47)
            v32 = T.alloc_fragment((128, 16), T.float32)
            T.copy(T.Tensor((T.ceildiv(D0_0, v21), v21), T.float32, arg0.data)[((((v29 * v21) + v28)) // v21):((((v29 * v21) + v28)) // v21) + 128, ((((v29 * v21) + v28)) % v21):((((v29 * v21) + v28)) % v21) + 16], v32)
            # v33 = ptr(arg1, _54)
            v34 = T.alloc_fragment((16, 256), T.float32)
            T.copy(T.Tensor((T.ceildiv(D1_0, v20), v20), T.float32, arg1.data)[((((v28 * v20) + v30)) // v20):((((v28 * v20) + v30)) // v20) + 16, ((((v28 * v20) + v30)) % v20):((((v28 * v20) + v30)) % v20) + 256], v34)
            v35 = T.alloc_fragment((128, 256), T.float32)
            for i0, i1 in T.Parallel(128, 256):
                v35[i0, i1] = v27[i0, i1]
            T.gemm(v32, v34, v35, clear_accum=False)
            for i0, i1 in T.Parallel(128, 256):
                v27[i0, i1] = v35[i0, i1]
        v36 = v19 * v11
        v37 = v18 * v10
        # v38 = ptr(arg2, _25)
        T.copy(v27, T.Tensor((T.ceildiv(D2_0, v20), v20), T.float32, arg2.data)[((((v36 * v20) + v37)) // v20):((((v36 * v20) + v37)) // v20) + 128, ((((v36 * v20) + v37)) % v20):((((v36 * v20) + v37)) % v20) + 256])

_compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async = None
def run(*args):
    global _compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async
    if _compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async is None:
        _compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async = tilelang.compile(launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async(*args)

