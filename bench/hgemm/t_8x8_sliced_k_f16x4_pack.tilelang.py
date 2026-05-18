import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hgemm_t_8x8_sliced_k_f16x4_pack(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = -64
        v9 = 16
        v10 = 1024
        v11 = 64
        v12 = 128
        v13 = 16
        v14 = 2
        v15 = 0
        v16 = 4
        v17 = 0.0
        v18 = True
        v19 = 8
        v20 = 7
        v21 = -1
        v22 = 32
        v23 = -8
        v24 = 2
        v25 = 3
        v26 = 4
        v27 = -128
        v28 = 0
        v29 = 1
        v30 = 128
        v31 = block_x
        v32 = T.cast(v31, T.int32)
        v33 = block_y
        v34 = T.cast(v33, T.int32)
        v35 = T.cast(arg3, T.int32)
        v36 = T.cast(arg4, T.int32)
        v37 = T.cast(arg5, T.int32)
        v38 = v23 - v37
        v39 = v37 + v20
        v40 = v39 < v28
        v41 = T.if_then_else(v40, v38, v39)
        v42 = v41 // v19
        v43 = v21 - v42
        v44 = T.if_then_else(v40, v43, v42)
        v45 = T.alloc_shared((1024,), T.float16)
        v46 = v33 * v30
        v47 = v31 * v30
        v48 = T.alloc_shared((16384,), T.float32)
        v49 = v34 * v12
        v50 = v49 - v35
        v51 = v50 >= v28
        v52 = v47 >= arg4
        v53 = v50 < v28
        v54 = v53 & v52
        v55 = v51 | v54
        v56 = v55 ^ v18
        for v57 in T.serial(0, 8):
            for v58 in T.serial(0, 8):
                v59 = v57 * v19
                v60 = v59 + v58
                # v61 = ptr(v48, _39)
                for i0, i1 in T.Parallel(16, 16):
                    if (v56):
                        v48[(((((0 + i0))) * (v10)) + (((((0 + i1))) * (v11)) + (v60)))] = (v17)
        for v62 in T.serial(0, v44):
            v63 = v62 * v19
            # v64 = ptr(arg0, _59)
            # v65 = ptr(v45, _65)
            for i0, i1 in T.Parallel(16, 16):
                if (v56):
                    v45[(((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) // (v14)), T.int32)) * (v19)) + (T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) % (v14)) == (v15)), (v15), (v16))), T.int32)))] = (T.if_then_else((v56), arg0[(((v63) + (T.cast((((v46) + ((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) // (v14))) * (arg5)), T.int32))) + (T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) % (v14)) == (v15)), (v15), (v16))), T.int32)))], 0))
            # v66 = ptr(arg0, _67)
            # v67 = ptr(v45, _70)
            for i0, i1 in T.Parallel(16, 16):
                if (v56):
                    v45[(((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) // (v14)), T.int32)) * (v19)) + ((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) % (v14)) == (v15)), (v15), (v16))), T.int32)) + (v29)))] = (T.if_then_else((v56), arg0[((((v63) + (T.cast((((v46) + ((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) // (v14))) * (arg5)), T.int32))) + (T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) % (v14)) == (v15)), (v15), (v16))), T.int32))) + (v29))], 0))
            # v68 = ptr(arg0, _72)
            # v69 = ptr(v45, _75)
            for i0, i1 in T.Parallel(16, 16):
                if (v56):
                    v45[(((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) // (v14)), T.int32)) * (v19)) + ((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) % (v14)) == (v15)), (v15), (v16))), T.int32)) + (v24)))] = (T.if_then_else((v56), arg0[((((v63) + (T.cast((((v46) + ((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) // (v14))) * (arg5)), T.int32))) + (T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) % (v14)) == (v15)), (v15), (v16))), T.int32))) + (v24))], 0))
            # v70 = ptr(arg0, _77)
            # v71 = ptr(v45, _80)
            for i0, i1 in T.Parallel(16, 16):
                if (v56):
                    v45[(((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) // (v14)), T.int32)) * (v19)) + ((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) % (v14)) == (v15)), (v15), (v16))), T.int32)) + (v25)))] = (T.if_then_else((v56), arg0[((((v63) + (T.cast((((v46) + ((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) // (v14))) * (arg5)), T.int32))) + (T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v13)) + (T.cast((((0 + i0))), T.int32))) % (v14)) == (v15)), (v15), (v16))), T.int32))) + (v25))], 0))
            for v72 in T.serial(0, 8):
                for v73 in T.serial(0, 8):
                    for v74 in T.serial(0, 8):
                        # v75 = ptr(v45, _89)
                        # v76 = ptr(arg1, _133)
                        v77 = v73 * v19
                        v78 = v77 + v74
                        # v79 = ptr(v48, _142)
                        for i0, i1 in T.Parallel(16, 16):
                            if (v56):
                                v48[(((((0 + i0))) * (v10)) + (((((0 + i1))) * (v11)) + (v78)))] = (((T.cast((T.if_then_else((v56), v45[((((v73) + ((((0 + i1))) * (v19))) * (v19)) + (v72))], 0)), T.float32)) * (T.cast((T.if_then_else((v56), arg1[(((((((((((0 + i0))) * (v19)) + ((v72) * (v12))) + (v74)) + ((v32) * (v12))) + ((((((((0 + i0))) * (v24)) + ((v72) * (v22))) + ((v74) // (v26))) // (v9)) * (v8))) + ((((((((0 + i0))) * (v19)) + ((v72) * (v12))) + (v74)) // (v11)) * (v11))) + ((((((((((0 + i0))) * (v24)) + ((v72) * (v22))) + ((v74) // (v26))) - ((((((((0 + i0))) * (v24)) + ((v72) * (v22))) + ((v74) // (v26))) // (v9)) * (v9))) + ((((((((0 + i0))) * (v19)) + ((v72) * (v12))) + (v74)) // (v11)) * (v9))) // (v22)) * (v27))) + ((((((((((((0 + i0))) * (v19)) + ((v72) * (v12))) + (v74)) // (v11)) // (v9)) * (v23)) + ((v62) * (v19))) + (((((((((0 + i0))) * (v24)) + ((v72) * (v22))) + ((v74) // (v26))) - ((((((((0 + i0))) * (v24)) + ((v72) * (v22))) + ((v74) // (v26))) // (v9)) * (v9))) + ((((((((0 + i0))) * (v19)) + ((v72) * (v12))) + (v74)) // (v11)) * (v9))) // (v22))) * (v36)))], 0)), T.float32))) + (T.if_then_else((v56), v48[(((((0 + i0))) * (v10)) + (((((0 + i1))) * (v11)) + (v78)))], 0)))
        for v80 in T.serial(0, 8):
            for v81 in T.serial(0, 8, 4):
                v82 = v80 * v19
                v83 = v82 + v81
                # v84 = ptr(v48, _39)
                v85 = v32 * v12
                # v86 = ptr(arg2, _58)
                for i0, i1 in T.Parallel(16, 16):
                    if (v56):
                        arg2[((((v81) + ((((0 + i0))) * (v19))) + (v85)) + ((((v80) + ((((0 + i1))) * (v19))) + (v49)) * (v36)))] = (T.cast((T.if_then_else((v56), v48[(((((0 + i0))) * (v10)) + (((((0 + i1))) * (v11)) + (v83)))], 0)), T.float16))
                v87 = v81 + v29
                v88 = v82 + v87
                # v89 = ptr(v48, _64)
                # v90 = ptr(arg2, _69)
                for i0, i1 in T.Parallel(16, 16):
                    if (v56):
                        arg2[(((((v81) + ((((0 + i0))) * (v19))) + (v85)) + ((((v80) + ((((0 + i1))) * (v19))) + (v49)) * (v36))) + (v29))] = (T.cast((T.if_then_else((v56), v48[(((((0 + i0))) * (v10)) + (((((0 + i1))) * (v11)) + (v88)))], 0)), T.float16))
                v91 = v81 + v24
                v92 = v82 + v91
                # v93 = ptr(v48, _75)
                # v94 = ptr(arg2, _80)
                for i0, i1 in T.Parallel(16, 16):
                    if (v56):
                        arg2[(((((v81) + ((((0 + i0))) * (v19))) + (v85)) + ((((v80) + ((((0 + i1))) * (v19))) + (v49)) * (v36))) + (v24))] = (T.cast((T.if_then_else((v56), v48[(((((0 + i0))) * (v10)) + (((((0 + i1))) * (v11)) + (v92)))], 0)), T.float16))
                v95 = v81 + v25
                v96 = v82 + v95
                # v97 = ptr(v48, _86)
                # v98 = ptr(arg2, _91)
                for i0, i1 in T.Parallel(16, 16):
                    if (v56):
                        arg2[(((((v81) + ((((0 + i0))) * (v19))) + (v85)) + ((((v80) + ((((0 + i1))) * (v19))) + (v49)) * (v36))) + (v25))] = (T.cast((T.if_then_else((v56), v48[(((((0 + i0))) * (v10)) + (((((0 + i1))) * (v11)) + (v96)))], 0)), T.float16))

_compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack = None
def run(*args):
    global _compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack
    if _compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack is None:
        _compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack = tilelang.compile(launch_hgemm_t_8x8_sliced_k_f16x4_pack, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hgemm_t_8x8_sliced_k_f16x4_pack(*args)

