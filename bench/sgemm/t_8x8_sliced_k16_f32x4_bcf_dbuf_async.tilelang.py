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
    v3 = v2 // v1
    v4 = arg3 + v0
    v5 = v4 // v1
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 7
        v9 = 6
        v10 = 5
        v11 = 4
        v12 = 0
        v13 = 3
        v14 = 2
        v15 = 4
        v16 = 128
        v17 = 1
        v18 = 64
        v19 = 2
        v20 = 0.0
        v21 = 8
        v22 = block_x
        v23 = block_y
        v24 = v23 * v16
        v25 = v22 * v16
        v26 = v24 + v18
        v27 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v27[i0, i1, i2, i3] = (((v20)))
        for v28 in T.serial(0, 4):
            v29 = T.cast(v28, T.int32)
            # v30 = ptr(arg2, _40)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.cast(((T.cast((((((v24) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v29)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))), T.int32)) * (v11)), T.int64)) // (v15))] = (v27[i0, i1, v28, v12])
            # v31 = ptr(arg2, v17)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast((((((v24) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v29)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))), T.int32)) * (v11)), T.int64)) // (v15)) + v17)] = (v27[i0, i1, v28, v17])
            # v32 = ptr(arg2, v14)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast((((((v24) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v29)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))), T.int32)) * (v11)), T.int64)) // (v15)) + v14)] = (v27[i0, i1, v28, v14])
            # v33 = ptr(arg2, v13)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast((((((v24) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v29)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))), T.int32)) * (v11)), T.int64)) // (v15)) + v13)] = (v27[i0, i1, v28, v13])
            # v34 = ptr(arg2, _53)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.cast(((T.cast(((((((v24) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v29)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))) + (v18)), T.int32)) * (v11)), T.int64)) // (v15))] = (v27[i0, i1, v28, v11])
            # v35 = ptr(arg2, v17)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast(((((((v24) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v29)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))) + (v18)), T.int32)) * (v11)), T.int64)) // (v15)) + v17)] = (v27[i0, i1, v28, v10])
            # v36 = ptr(arg2, v14)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast(((((((v24) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v29)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))) + (v18)), T.int32)) * (v11)), T.int64)) // (v15)) + v14)] = (v27[i0, i1, v28, v9])
            # v37 = ptr(arg2, v13)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast(((((((v24) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v29)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))) + (v18)), T.int32)) * (v11)), T.int64)) // (v15)) + v13)] = (v27[i0, i1, v28, v8])
        for v38 in T.serial(0, 4):
            v39 = T.cast(v38, T.int32)
            # v40 = ptr(arg2, _40)
            v41 = (v38 + 4)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.cast(((T.cast((((((v26) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v39)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))), T.int32)) * (v11)), T.int64)) // (v15))] = (v27[i0, i1, v41, v12])
            # v42 = ptr(arg2, v17)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast((((((v26) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v39)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))), T.int32)) * (v11)), T.int64)) // (v15)) + v17)] = (v27[i0, i1, v41, v17])
            # v43 = ptr(arg2, v14)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast((((((v26) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v39)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))), T.int32)) * (v11)), T.int64)) // (v15)) + v14)] = (v27[i0, i1, v41, v14])
            # v44 = ptr(arg2, v13)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast((((((v26) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v39)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))), T.int32)) * (v11)), T.int64)) // (v15)) + v13)] = (v27[i0, i1, v41, v13])
            # v45 = ptr(arg2, _54)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.cast(((T.cast(((((((v26) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v39)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))) + (v18)), T.int32)) * (v11)), T.int64)) // (v15))] = (v27[i0, i1, v41, v11])
            # v46 = ptr(arg2, v17)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast(((((((v26) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v39)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))) + (v18)), T.int32)) * (v11)), T.int64)) // (v15)) + v17)] = (v27[i0, i1, v41, v10])
            # v47 = ptr(arg2, v14)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast(((((((v26) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v39)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))) + (v18)), T.int32)) * (v11)), T.int64)) // (v15)) + v14)] = (v27[i0, i1, v41, v9])
            # v48 = ptr(arg2, v13)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(((T.cast(((T.cast(((((((v26) + (((T.cast((((0 + i1))), T.int32)) * (v21)) // (v19))) + (v39)) * (arg4)) + ((v25) + (((T.cast((((0 + i0))), T.int32)) * (v21)) // (v19)))) + (v18)), T.int32)) * (v11)), T.int64)) // (v15)) + v13)] = (v27[i0, i1, v41, v8])

_compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async = None
def run(*args):
    global _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async
    if _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async is None:
        _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async = tilelang.compile(launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async(*args)

