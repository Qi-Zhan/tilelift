import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 67
        v9 = 66
        v10 = 65
        v11 = 128
        v12 = 64
        v13 = 6
        v14 = 5
        v15 = 4
        v16 = 0.0
        v17 = True
        v18 = 7
        v19 = 2
        v20 = 3
        v21 = 0
        v22 = 1
        v23 = 128
        v24 = block_x
        v25 = T.cast(v24, T.int32)
        v26 = block_y
        v27 = T.cast(v26, T.int32)
        v28 = T.cast(arg3, T.int32)
        v29 = T.cast(arg4, T.int32)
        v30 = v24 * v23
        v31 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v31[i0, i1, i2, i3] = (((v16)))
        v32 = v27 * v11
        v33 = v32 - v28
        v34 = v33 >= v21
        v35 = v30 >= arg4
        v36 = v33 < v21
        v37 = v36 & v35
        v38 = v34 | v37
        v39 = v38 ^ v17
        for v40 in T.serial(0, 4):
            v41 = v25 * v11
            # v42 = ptr(arg2, _40)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[((((((0 + i0))) * (v15)) + (v41)) + ((((v40) + ((((0 + i1))) * (v15))) + (v32)) * (v29)))] = (T.cast((v31[i0, i1, v40, v21]), T.float16))
            # v43 = ptr(arg2, _45)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v41)) + ((((v40) + ((((0 + i1))) * (v15))) + (v32)) * (v29))) + (v22))] = (T.cast((v31[i0, i1, v40, v22]), T.float16))
            # v44 = ptr(arg2, _50)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v41)) + ((((v40) + ((((0 + i1))) * (v15))) + (v32)) * (v29))) + (v19))] = (T.cast((v31[i0, i1, v40, v19]), T.float16))
            # v45 = ptr(arg2, _55)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v41)) + ((((v40) + ((((0 + i1))) * (v15))) + (v32)) * (v29))) + (v20))] = (T.cast((v31[i0, i1, v40, v20]), T.float16))
            # v46 = ptr(arg2, _59)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v41)) + ((((v40) + ((((0 + i1))) * (v15))) + (v32)) * (v29))) + (v12))] = (T.cast((v31[i0, i1, v40, v15]), T.float16))
            # v47 = ptr(arg2, _64)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v41)) + ((((v40) + ((((0 + i1))) * (v15))) + (v32)) * (v29))) + (v10))] = (T.cast((v31[i0, i1, v40, v14]), T.float16))
            # v48 = ptr(arg2, _69)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v41)) + ((((v40) + ((((0 + i1))) * (v15))) + (v32)) * (v29))) + (v9))] = (T.cast((v31[i0, i1, v40, v13]), T.float16))
            # v49 = ptr(arg2, _74)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v41)) + ((((v40) + ((((0 + i1))) * (v15))) + (v32)) * (v29))) + (v8))] = (T.cast((v31[i0, i1, v40, v18]), T.float16))
        for v50 in T.serial(0, 4):
            v51 = (v50 + 4)
            v52 = v25 * v11
            # v53 = ptr(arg2, _42)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[((((((0 + i0))) * (v15)) + (v52)) + (((((v50) + ((((0 + i1))) * (v15))) + (v32)) + (v12)) * (v29)))] = (T.cast((v31[i0, i1, v51, v21]), T.float16))
            # v54 = ptr(arg2, _47)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v52)) + (((((v50) + ((((0 + i1))) * (v15))) + (v32)) + (v12)) * (v29))) + (v22))] = (T.cast((v31[i0, i1, v51, v22]), T.float16))
            # v55 = ptr(arg2, _52)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v52)) + (((((v50) + ((((0 + i1))) * (v15))) + (v32)) + (v12)) * (v29))) + (v19))] = (T.cast((v31[i0, i1, v51, v19]), T.float16))
            # v56 = ptr(arg2, _57)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v52)) + (((((v50) + ((((0 + i1))) * (v15))) + (v32)) + (v12)) * (v29))) + (v20))] = (T.cast((v31[i0, i1, v51, v20]), T.float16))
            # v57 = ptr(arg2, _61)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v52)) + (((((v50) + ((((0 + i1))) * (v15))) + (v32)) + (v12)) * (v29))) + (v12))] = (T.cast((v31[i0, i1, v51, v15]), T.float16))
            # v58 = ptr(arg2, _66)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v52)) + (((((v50) + ((((0 + i1))) * (v15))) + (v32)) + (v12)) * (v29))) + (v10))] = (T.cast((v31[i0, i1, v51, v14]), T.float16))
            # v59 = ptr(arg2, _71)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v52)) + (((((v50) + ((((0 + i1))) * (v15))) + (v32)) + (v12)) * (v29))) + (v9))] = (T.cast((v31[i0, i1, v51, v13]), T.float16))
            # v60 = ptr(arg2, _76)
            for i0, i1 in T.Parallel(16, 16):
                if (v39):
                    arg2[(((((((0 + i0))) * (v15)) + (v52)) + (((((v50) + ((((0 + i1))) * (v15))) + (v32)) + (v12)) * (v29))) + (v8))] = (T.cast((v31[i0, i1, v51, v18]), T.float16))

_compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf = None
def run(*args):
    global _compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf
    if _compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf is None:
        _compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf = tilelang.compile(launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack_bcf(*args)

