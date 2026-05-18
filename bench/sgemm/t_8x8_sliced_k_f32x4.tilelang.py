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
        v18 = 1024
        v19 = 64
        v20 = 8
        v21 = 128
        v22 = 7
        v23 = 4
        v24 = 0.0
        v25 = 8
        v26 = 4
        v27 = 0
        v28 = 2
        v29 = 16
        v30 = block_x
        v31 = block_y
        v32 = arg5 + v22
        v33 = v32 // v25
        v34 = T.cast(v33, T.int32)
        v35 = T.alloc_shared((1024,), T.float32)
        v36 = v31 * v21
        v37 = v30 * v21
        v38 = T.alloc_shared((16384,), T.float32)
        v41 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v41[i0, i1, i2, i3] = (0.0)
        for v40 in T.serial(0, v34):
            # v48 = ptr(v35, _37)
            # v50 = ptr(v35, _46)
            # v51 = ptr(v35, v15)
            # v52 = ptr(v35, v14)
            # v53 = ptr(v35, v13)
            v54 = T.cast(v40, T.int32)
            v55 = v54 * v25
            # v56 = ptr(arg0, _63)
            for i0, i1 in T.Parallel(16, 16):
                v35[(((T.cast(((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2)), T.int32)) * (8)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))), T.int32)) * (4)), T.int64)) // (4)))] = (arg0[((T.cast(((T.cast(((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2))) * (arg5)) + ((v55) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))))), T.int32)) * (4)), T.int64)) // (4))])
            # v57 = ptr(arg0, v13)
            for i0, i1 in T.Parallel(16, 16):
                v35[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2)), T.int32)) * (8)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))), T.int32)) * (4)), T.int64)) // (4))) + v13)] = (arg0[(((T.cast(((T.cast(((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2))) * (arg5)) + ((v55) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))))), T.int32)) * (4)), T.int64)) // (4)) + v13)])
            # v58 = ptr(arg0, v14)
            for i0, i1 in T.Parallel(16, 16):
                v35[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2)), T.int32)) * (8)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))), T.int32)) * (4)), T.int64)) // (4))) + v14)] = (arg0[(((T.cast(((T.cast(((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2))) * (arg5)) + ((v55) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))))), T.int32)) * (4)), T.int64)) // (4)) + v14)])
            # v59 = ptr(arg0, v15)
            for i0, i1 in T.Parallel(16, 16):
                v35[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2)), T.int32)) * (8)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))), T.int32)) * (4)), T.int64)) // (4))) + v15)] = (arg0[(((T.cast(((T.cast(((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2))) * (arg5)) + ((v55) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))))), T.int32)) * (4)), T.int64)) // (4)) + v15)])
            v61 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v61[i0, i1, i2, i3] = v41[i0, i1, i2, i3]
            for v60 in T.serial(0, 8):
                v63 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v63[i0, i1, i2, i3] = v61[i0, i1, i2, i3]
                for v62 in T.serial(0, 8):
                    # v64 = ptr(v35, _79)
                    v66 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v66[i0, i1, i2, i3] = v63[i0, i1, i2, i3]
                    for v65 in T.serial(0, 8):
                        v68 = T.cast(v30, T.int32)
                        v76 = T.cast(arg4, T.int32)
                        # v77 = ptr(arg1, _127)
                        v78 = v62 * v20
                        v79 = v78 + v65
                        # v81 = ptr(v38, _138)
                        for i0, i1 in T.Parallel(16, 16):
                            v38[(((((0 + i0))) * (1024)) + (((((0 + i1))) * (64)) + (v79)))] = ((v38[(((((0 + i0))) * (1024)) + (((((0 + i1))) * (64)) + (v79)))]) + ((v35[((((v62) + ((((0 + i1))) * (8))) * (8)) + (v60))]) * (arg1[(((((((((((0 + i0))) * (8)) + ((v60) * (128))) + (v65)) + ((v68) * (128))) + ((((((((0 + i0))) * (2)) + ((v60) * (32))) + ((v65) // (4))) // (16)) * (-64))) + ((((((((0 + i0))) * (8)) + ((v60) * (128))) + (v65)) // (64)) * (64))) + ((((((((((0 + i0))) * (2)) + ((v60) * (32))) + ((v65) // (4))) - ((((((((0 + i0))) * (2)) + ((v60) * (32))) + ((v65) // (4))) // (16)) * (16))) + ((((((((0 + i0))) * (8)) + ((v60) * (128))) + (v65)) // (64)) * (16))) // (32)) * (-128))) + ((((((((((((0 + i0))) * (8)) + ((v60) * (128))) + (v65)) // (64)) // (16)) * (-8)) + ((v40) * (8))) + (((((((((0 + i0))) * (2)) + ((v60) * (32))) + ((v65) // (4))) - ((((((((0 + i0))) * (2)) + ((v60) * (32))) + ((v65) // (4))) // (16)) * (16))) + ((((((((0 + i0))) * (8)) + ((v60) * (128))) + (v65)) // (64)) * (16))) // (32))) * (v76)))])))
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v66[i0, i1, i2, i3] = v66[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v63[i0, i1, i2, i3] = v66[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v61[i0, i1, i2, i3] = v63[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v41[i0, i1, i2, i3] = v61[i0, i1, i2, i3]
        for v83 in T.serial(0, 8):
            v84 = T.cast(v83, T.int32)
            # v86 = ptr(v38, _31)
            # v88 = ptr(v38, _34)
            v89 = v83 * v20
            # v90 = ptr(v38, v89)
            for v91 in T.serial(0, 8, 4):
                v92 = T.cast(v91, T.int32)
                # v95 = ptr(arg2, _47)
                v96 = v91 * v23
                v97 = T.cast(v96, T.int64)
                v98 = v97 // v16
                # v99 = ptr(v38, v98)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (8))) + (v84)) * (arg4)) + (((v37) + ((T.cast((((0 + i0))), T.int32)) * (8))) + (v92))), T.int32)) * (4)), T.int64)) // (4))] = (v38[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v89) + v98)])
                # v100 = ptr(v38, v13)
                # v101 = ptr(arg2, v13)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (8))) + (v84)) * (arg4)) + (((v37) + ((T.cast((((0 + i0))), T.int32)) * (8))) + (v92))), T.int32)) * (4)), T.int64)) // (4)) + v13)] = (v38[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v89) + v98) + v13)])
                # v102 = ptr(v38, v14)
                # v103 = ptr(arg2, v14)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (8))) + (v84)) * (arg4)) + (((v37) + ((T.cast((((0 + i0))), T.int32)) * (8))) + (v92))), T.int32)) * (4)), T.int64)) // (4)) + v14)] = (v38[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v89) + v98) + v14)])
                # v104 = ptr(v38, v15)
                # v105 = ptr(arg2, v15)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (8))) + (v84)) * (arg4)) + (((v37) + ((T.cast((((0 + i0))), T.int32)) * (8))) + (v92))), T.int32)) * (4)), T.int64)) // (4)) + v15)] = (v38[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v89) + v98) + v15)])

_compiled_launch_sgemm_t_8x8_sliced_k_f32x4 = None
def run(*args):
    global _compiled_launch_sgemm_t_8x8_sliced_k_f32x4
    if _compiled_launch_sgemm_t_8x8_sliced_k_f32x4 is None:
        _compiled_launch_sgemm_t_8x8_sliced_k_f32x4 = tilelang.compile(launch_sgemm_t_8x8_sliced_k_f32x4, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x8_sliced_k_f32x4(*args)

