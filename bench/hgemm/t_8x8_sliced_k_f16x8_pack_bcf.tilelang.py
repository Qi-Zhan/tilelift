import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 128
        v9 = 6
        v10 = 5
        v11 = 4
        v12 = 0.0
        v13 = True
        v14 = 8
        v15 = 7
        v16 = 2
        v17 = 3
        v18 = 0
        v19 = 1
        v20 = 128
        v21 = block_x
        v22 = T.cast(v21, T.int32)
        v23 = block_y
        v24 = T.cast(v23, T.int32)
        v25 = T.cast(arg3, T.int32)
        v26 = T.cast(arg4, T.int32)
        v27 = v21 * v20
        v28 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v28[i0, i1, i2, i3] = (((v12)))
        v29 = v24 * v8
        v30 = v29 - v25
        v31 = v30 >= v18
        v32 = v27 >= arg4
        v33 = v30 < v18
        v34 = v33 & v32
        v35 = v31 | v34
        v36 = v35 ^ v13
        for v37 in T.serial(0, 8):
            v38 = v22 * v8
            # v39 = ptr(arg2, _39)
            for i0, i1 in T.Parallel(16, 16):
                if (v36):
                    arg2[((((((0 + i0))) * (v14)) + (v38)) + ((((v37) + ((((0 + i1))) * (v14))) + (v29)) * (v26)))] = (T.cast((v28[i0, i1, v37, v18]), T.float16))
            # v40 = ptr(arg2, _44)
            for i0, i1 in T.Parallel(16, 16):
                if (v36):
                    arg2[(((((((0 + i0))) * (v14)) + (v38)) + ((((v37) + ((((0 + i1))) * (v14))) + (v29)) * (v26))) + (v19))] = (T.cast((v28[i0, i1, v37, v19]), T.float16))
            # v41 = ptr(arg2, _49)
            for i0, i1 in T.Parallel(16, 16):
                if (v36):
                    arg2[(((((((0 + i0))) * (v14)) + (v38)) + ((((v37) + ((((0 + i1))) * (v14))) + (v29)) * (v26))) + (v16))] = (T.cast((v28[i0, i1, v37, v16]), T.float16))
            # v42 = ptr(arg2, _54)
            for i0, i1 in T.Parallel(16, 16):
                if (v36):
                    arg2[(((((((0 + i0))) * (v14)) + (v38)) + ((((v37) + ((((0 + i1))) * (v14))) + (v29)) * (v26))) + (v17))] = (T.cast((v28[i0, i1, v37, v17]), T.float16))
            # v43 = ptr(arg2, _59)
            for i0, i1 in T.Parallel(16, 16):
                if (v36):
                    arg2[(((((((0 + i0))) * (v14)) + (v38)) + ((((v37) + ((((0 + i1))) * (v14))) + (v29)) * (v26))) + (v11))] = (T.cast((v28[i0, i1, v37, v11]), T.float16))
            # v44 = ptr(arg2, _64)
            for i0, i1 in T.Parallel(16, 16):
                if (v36):
                    arg2[(((((((0 + i0))) * (v14)) + (v38)) + ((((v37) + ((((0 + i1))) * (v14))) + (v29)) * (v26))) + (v10))] = (T.cast((v28[i0, i1, v37, v10]), T.float16))
            # v45 = ptr(arg2, _69)
            for i0, i1 in T.Parallel(16, 16):
                if (v36):
                    arg2[(((((((0 + i0))) * (v14)) + (v38)) + ((((v37) + ((((0 + i1))) * (v14))) + (v29)) * (v26))) + (v9))] = (T.cast((v28[i0, i1, v37, v9]), T.float16))
            # v46 = ptr(arg2, _74)
            for i0, i1 in T.Parallel(16, 16):
                if (v36):
                    arg2[(((((((0 + i0))) * (v14)) + (v38)) + ((((v37) + ((((0 + i1))) * (v14))) + (v29)) * (v26))) + (v15))] = (T.cast((v28[i0, i1, v37, v15]), T.float16))

_compiled_launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf = None
def run(*args):
    global _compiled_launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf
    if _compiled_launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf is None:
        _compiled_launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf = tilelang.compile(launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf(*args)

