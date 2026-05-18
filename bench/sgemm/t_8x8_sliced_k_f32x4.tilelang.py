import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x8_sliced_k_f32x4(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 127
    v1 = 128
    v2 = arg4 + v0
    v3 = v2 // v1
    v4 = arg3 + v0
    v5 = v4 // v1
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = -8
        v9 = -128
        v10 = -64
        v11 = 16
        v12 = 32
        v13 = 1
        v14 = 2
        v15 = 3
        v16 = 4
        v17 = 128
        v18 = 64
        v19 = 8
        v20 = 128
        v21 = 7
        v22 = 4
        v23 = 0.0
        v24 = 8
        v25 = 4
        v26 = 0
        v27 = 2
        v28 = 16
        v29 = block_x
        v30 = block_y
        v31 = arg5 + v21
        v32 = v31 // v24
        v33 = T.cast(v32, T.int32)
        v34 = T.alloc_shared((1024,), T.float32)
        v35 = v30 * v20
        v36 = v29 * v20
        v38 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v38[i0, i1, i2, i3] = ((((v23))))
        for v37 in T.serial(0, v33):
            # v39 = ptr(v34, _39)
            # v40 = ptr(v34, _48)
            # v41 = ptr(v34, v15)
            # v42 = ptr(v34, v14)
            # v43 = ptr(v34, v13)
            v44 = T.cast(v37, T.int32)
            v45 = v44 * v24
            # v46 = ptr(arg0, _65)
            for i0, i1 in T.Parallel(16, 16):
                v34[(((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v19)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) % (v27)) == (v26)), (v26), (v25))), T.int32)) * (v22)), T.int64)) // (v16)))] = (arg0[((T.cast(((T.cast(((((v35) + ((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg5)) + ((v45) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) % (v27)) == (v26)), (v26), (v25))))), T.int32)) * (v22)), T.int64)) // (v16))])
            # v47 = ptr(arg0, v13)
            for i0, i1 in T.Parallel(16, 16):
                v34[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v19)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) % (v27)) == (v26)), (v26), (v25))), T.int32)) * (v22)), T.int64)) // (v16))) + v13)] = (arg0[(((T.cast(((T.cast(((((v35) + ((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg5)) + ((v45) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) % (v27)) == (v26)), (v26), (v25))))), T.int32)) * (v22)), T.int64)) // (v16)) + v13)])
            # v48 = ptr(arg0, v14)
            for i0, i1 in T.Parallel(16, 16):
                v34[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v19)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) % (v27)) == (v26)), (v26), (v25))), T.int32)) * (v22)), T.int64)) // (v16))) + v14)] = (arg0[(((T.cast(((T.cast(((((v35) + ((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg5)) + ((v45) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) % (v27)) == (v26)), (v26), (v25))))), T.int32)) * (v22)), T.int64)) // (v16)) + v14)])
            # v49 = ptr(arg0, v15)
            for i0, i1 in T.Parallel(16, 16):
                v34[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v19)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) % (v27)) == (v26)), (v26), (v25))), T.int32)) * (v22)), T.int64)) // (v16))) + v15)] = (arg0[(((T.cast(((T.cast(((((v35) + ((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg5)) + ((v45) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v28)) + (T.cast((((0 + i0))), T.int32))) % (v27)) == (v26)), (v26), (v25))))), T.int32)) * (v22)), T.int64)) // (v16)) + v15)])
            v51 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v51[i0, i1, i2, i3] = v38[i0, i1, i2, i3]
            for v50 in T.serial(0, 8):
                v53 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v53[i0, i1, i2, i3] = v51[i0, i1, i2, i3]
                for v52 in T.serial(0, 8):
                    # v54 = ptr(v34, _81)
                    v56 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v56[i0, i1, i2, i3] = v53[i0, i1, i2, i3]
                    for v55 in T.serial(0, 8):
                        v57 = T.cast(v29, T.int32)
                        v58 = T.cast(arg4, T.int32)
                        # v59 = ptr(arg1, _129)
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v56[i0, i1, i2, i3] = (v56[i0, i1, i2, i3])
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v53[i0, i1, i2, i3] = v56[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v51[i0, i1, i2, i3] = v53[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v38[i0, i1, i2, i3] = v51[i0, i1, i2, i3]
        for v60 in T.serial(0, 8):
            v61 = T.cast(v60, T.int32)
            for v62 in T.serial(0, 8, 4):
                v63 = T.cast(v62, T.int32)
                # v64 = ptr(arg2, _41)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[((T.cast(((T.cast((((((v35) + ((T.cast((((0 + i1))), T.int32)) * (v24))) + (v61)) * (arg4)) + (((v36) + ((T.cast((((0 + i0))), T.int32)) * (v24))) + (v63))), T.int32)) * (v22)), T.int64)) // (v16))] = (v38[i0, i1, v60, v62])
                v65 = ((((v60 * 8) + v62) + 1) // 8)
                v66 = ((((v60 * 8) + v62) + (((((v60 * 8) + v62) + 1) // 8) * -8)) + 1)
                # v67 = ptr(arg2, v13)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v35) + ((T.cast((((0 + i1))), T.int32)) * (v24))) + (v61)) * (arg4)) + (((v36) + ((T.cast((((0 + i0))), T.int32)) * (v24))) + (v63))), T.int32)) * (v22)), T.int64)) // (v16)) + v13)] = (v38[i0, i1, v65, v66])
                v68 = ((((v60 * 8) + v62) + 2) // 8)
                v69 = ((((v60 * 8) + v62) + (((((v60 * 8) + v62) + 2) // 8) * -8)) + 2)
                # v70 = ptr(arg2, v14)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v35) + ((T.cast((((0 + i1))), T.int32)) * (v24))) + (v61)) * (arg4)) + (((v36) + ((T.cast((((0 + i0))), T.int32)) * (v24))) + (v63))), T.int32)) * (v22)), T.int64)) // (v16)) + v14)] = (v38[i0, i1, v68, v69])
                v71 = ((((v60 * 8) + v62) + 3) // 8)
                v72 = ((((v60 * 8) + v62) + (((((v60 * 8) + v62) + 3) // 8) * -8)) + 3)
                # v73 = ptr(arg2, v15)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v35) + ((T.cast((((0 + i1))), T.int32)) * (v24))) + (v61)) * (arg4)) + (((v36) + ((T.cast((((0 + i0))), T.int32)) * (v24))) + (v63))), T.int32)) * (v22)), T.int64)) // (v16)) + v15)] = (v38[i0, i1, v71, v72])

_compiled_launch_sgemm_t_8x8_sliced_k_f32x4 = None
def run(*args):
    global _compiled_launch_sgemm_t_8x8_sliced_k_f32x4
    if _compiled_launch_sgemm_t_8x8_sliced_k_f32x4 is None:
        _compiled_launch_sgemm_t_8x8_sliced_k_f32x4 = tilelang.compile(launch_sgemm_t_8x8_sliced_k_f32x4, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x8_sliced_k_f32x4(*args)

