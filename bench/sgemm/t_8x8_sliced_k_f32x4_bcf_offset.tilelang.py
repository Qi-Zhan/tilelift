import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 6
        v9 = 5
        v10 = 4
        v11 = 128
        v12 = True
        v13 = 64
        v14 = 2
        v15 = 0.0
        v16 = 8
        v17 = 4
        v18 = 7
        v19 = 2
        v20 = 3
        v21 = 0
        v22 = 1
        v23 = 128
        v24 = block_x
        v25 = block_y
        v26 = T.cast(v25, T.int32)
        v27 = T.cast(arg3, T.int32)
        v28 = v25 * v23
        v29 = v24 * v23
        v30 = v28 + v13
        v31 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v31[i0, i1, i2, i3] = (((v15)))
        v32 = v26 * v11
        v33 = v32 - v27
        v34 = v33 >= v21
        v35 = v29 >= arg4
        v36 = v33 < v21
        v37 = v36 & v35
        v38 = v34 | v37
        v39 = v38 ^ v12
        for v40 in T.serial(0, 4):
            v41 = T.cast(v40, T.int32)
            # v42 = ptr(arg2, _49)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[((T.cast(((T.cast((((((v28) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v41)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))), T.int32)) * (v17)), T.int64)) // (v10))] = (v31[i0, i1, v40, v21])
            # v43 = ptr(arg2, v22)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast((((((v28) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v41)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))), T.int32)) * (v17)), T.int64)) // (v10)) + v22)] = (v31[i0, i1, v40, v22])
            # v44 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast((((((v28) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v41)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))), T.int32)) * (v17)), T.int64)) // (v10)) + v19)] = (v31[i0, i1, v40, v19])
            # v45 = ptr(arg2, v20)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast((((((v28) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v41)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))), T.int32)) * (v17)), T.int64)) // (v10)) + v20)] = (v31[i0, i1, v40, v20])
            # v46 = ptr(arg2, _64)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[((T.cast(((T.cast(((((((v28) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v41)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))) + (v13)), T.int32)) * (v17)), T.int64)) // (v10))] = (v31[i0, i1, v40, v17])
            # v47 = ptr(arg2, v22)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast(((((((v28) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v41)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))) + (v13)), T.int32)) * (v17)), T.int64)) // (v10)) + v22)] = (v31[i0, i1, v40, v9])
            # v48 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast(((((((v28) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v41)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))) + (v13)), T.int32)) * (v17)), T.int64)) // (v10)) + v19)] = (v31[i0, i1, v40, v8])
            # v49 = ptr(arg2, v20)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast(((((((v28) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v41)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))) + (v13)), T.int32)) * (v17)), T.int64)) // (v10)) + v20)] = (v31[i0, i1, v40, v18])
        for v50 in T.serial(0, 4):
            v51 = T.cast(v50, T.int32)
            # v52 = ptr(arg2, _49)
            v53 = (v50 + 4)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[((T.cast(((T.cast((((((v30) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v51)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))), T.int32)) * (v17)), T.int64)) // (v10))] = (v31[i0, i1, v53, v21])
            # v54 = ptr(arg2, v22)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast((((((v30) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v51)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))), T.int32)) * (v17)), T.int64)) // (v10)) + v22)] = (v31[i0, i1, v53, v22])
            # v55 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast((((((v30) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v51)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))), T.int32)) * (v17)), T.int64)) // (v10)) + v19)] = (v31[i0, i1, v53, v19])
            # v56 = ptr(arg2, v20)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast((((((v30) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v51)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))), T.int32)) * (v17)), T.int64)) // (v10)) + v20)] = (v31[i0, i1, v53, v20])
            # v57 = ptr(arg2, _65)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[((T.cast(((T.cast(((((((v30) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v51)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))) + (v13)), T.int32)) * (v17)), T.int64)) // (v10))] = (v31[i0, i1, v53, v17])
            # v58 = ptr(arg2, v22)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast(((((((v30) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v51)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))) + (v13)), T.int32)) * (v17)), T.int64)) // (v10)) + v22)] = (v31[i0, i1, v53, v9])
            # v59 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast(((((((v30) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v51)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))) + (v13)), T.int32)) * (v17)), T.int64)) // (v10)) + v19)] = (v31[i0, i1, v53, v8])
            # v60 = ptr(arg2, v20)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((T.cast(((T.cast(((((((v30) + (((T.cast((((0 + i1))), T.int32)) * (v16)) // (v14))) + (v51)) * (arg4)) + ((v29) + (((T.cast((((0 + i0))), T.int32)) * (v16)) // (v14)))) + (v13)), T.int32)) * (v17)), T.int64)) // (v10)) + v20)] = (v31[i0, i1, v53, v18])

_compiled_launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset = None
def run(*args):
    global _compiled_launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset
    if _compiled_launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset is None:
        _compiled_launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset = tilelang.compile(launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x8_sliced_k_f32x4_bcf_offset(*args)

