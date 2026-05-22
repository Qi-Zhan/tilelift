import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_maxpool3d(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 2
    v1 = 8
    v2 = 4
    v3 = 7
    v4 = 3
    v5 = T.truncdiv(arg2, v0)
    v6 = T.truncdiv(arg3, v0)
    v7 = v5 + v3
    v8 = T.truncdiv(v7, v1)
    v9 = v6 + v3
    v10 = T.truncdiv(v9, v1)
    v11 = arg4 + v4
    v12 = T.truncdiv(v11, v2)
    v13 = T.cast(v8, T.int32)
    v14 = T.cast(v10, T.int32)
    v15 = T.cast(v12, T.int32)
    with T.Kernel(v13, v14, v15, threads=128) as (block_x, block_y, block_z):
        v16 = 6
        v17 = 3
        v18 = 7
        v19 = 4
        v20 = 16
        v21 = 2
        v22 = 8
        v23 = 0.0
        v24 = True
        v25 = 4
        v26 = 8
        v27 = 2
        v28 = block_x
        v29 = block_y
        v30 = block_z
        v32 = T.cast(v28, T.int32)
        v33 = v32 * v22
        v35 = T.cast(v29, T.int32)
        v36 = v35 * v22
        v38 = T.cast(v30, T.int32)
        v39 = v38 * v19
        v40 = T.truncdiv(arg3, v27)
        v41 = T.cast(v40, T.int32)
        v42 = T.truncdiv(arg2, v27)
        v43 = T.cast(v42, T.int32)
        # v44 = ptr(arg1, _32)
        v47 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v47[i0] = (0.0)
        for v46 in T.serial(0, 2):
            v49 = v29 * v26
            v50 = v30 * v25
            v52 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v52[i0] = v47[i0]
            for v51 in T.serial(0, 2):
                v54 = v32 * v20
                v55 = v35 * v20
                v56 = T.cast(arg3, T.int32)
                v57 = T.cast(arg2, T.int32)
                # v58 = ptr(arg0, _92)
                for i0 in T.Parallel(256):
                    v52[i0] = (T.if_then_else(((T.if_then_else((T.if_then_else(((v43) <= (((0 + i0) & (7)) + (v33))), (True), (((v49) + (T.cast((((0 + i0) >> (3)) & (7)), T.int32))) >= (v40)))), (True), (((v50) + (T.cast(((0 + i0) >> (6)), T.int32))) >= (arg4)))) != (True)), (T.max(v52[i0], (T.if_then_else(((T.if_then_else((T.if_then_else(((v43) <= (((0 + i0) & (7)) + (v33))), (True), (((v49) + (T.cast((((0 + i0) >> (3)) & (7)), T.int32))) >= (v40)))), (True), (((v50) + (T.cast(((0 + i0) >> (6)), T.int32))) >= (arg4)))) != (True)), arg0[((((v51) + (((0 + i0) & (7)) * (2))) + (v54)) + (((((v46) + ((((0 + i0) >> (3)) & (7)) * (2))) + (v55)) + ((((0 + i0) >> (6)) + (v39)) * (v56))) * (v57)))], 0)))), v52[i0]))
            for i0 in T.Parallel(256):
                v47[i0] = (T.if_then_else(((T.if_then_else((T.if_then_else(((v43) <= (((0 + i0) & (7)) + (v33))), (True), (((v49) + (T.cast((((0 + i0) >> (3)) & (7)), T.int32))) >= (v40)))), (True), (((v50) + (T.cast(((0 + i0) >> (6)), T.int32))) >= (arg4)))) != (True)), v52[i0], v47[i0]))
        v60 = v29 * v26
        v61 = v30 * v25
        for i0 in T.Parallel(256):
            if ((T.if_then_else((T.if_then_else(((v43) <= (((0 + i0) & (7)) + (v33))), (True), (((v60) + (T.cast((((0 + i0) >> (3)) & (7)), T.int32))) >= (v40)))), (True), (((v61) + (T.cast(((0 + i0) >> (6)), T.int32))) >= (arg4)))) != (True)):
                arg1[((((0 + i0) & (7)) + (v33)) + ((((((0 + i0) >> (3)) & (7)) + (v36)) + ((((0 + i0) >> (6)) + (v39)) * (v41))) * (v43)))] = v47[i0]

_compiled_launch_hecbench_maxpool3d = None
def run(*args):
    global _compiled_launch_hecbench_maxpool3d
    if _compiled_launch_hecbench_maxpool3d is None:
        _compiled_launch_hecbench_maxpool3d = tilelang.compile(launch_hecbench_maxpool3d, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_maxpool3d(*args)

