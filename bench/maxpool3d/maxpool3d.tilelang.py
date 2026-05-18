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
    v5 = arg2 // v0
    v6 = arg3 // v0
    v7 = v5 + v3
    v8 = v7 // v1
    v9 = v6 + v3
    v10 = v9 // v1
    v11 = arg4 + v4
    v12 = v11 // v2
    v13 = T.cast(v8, T.int32)
    v14 = T.cast(v10, T.int32)
    v15 = T.cast(v12, T.int32)
    with T.Kernel(v13, v14, v15, threads=128) as (block_x, block_y, block_z):
        v16 = 8
        v17 = 4
        v18 = 16
        v19 = 2
        v20 = 0.0
        v21 = True
        v22 = 4
        v23 = 8
        v24 = 2
        v25 = block_x
        v26 = T.cast(v25, T.int32)
        v27 = block_y
        v28 = T.cast(v27, T.int32)
        v29 = block_z
        v30 = T.cast(v29, T.int32)
        v31 = T.cast(arg3, T.int32)
        v32 = arg2 // v24
        v33 = T.cast(v32, T.int32)
        v34 = arg3 // v24
        v35 = T.cast(v34, T.int32)
        v36 = T.cast(arg2, T.int32)
        v37 = v27 * v23
        v38 = v29 * v22
        v42 = T.alloc_fragment((8, 8, 4), T.float32)
        for i0, i1, i2 in T.Parallel(8, 8, 4):
            v42[i0, i1, i2] = (0.0)
        for v41 in T.serial(0, 2):
            v44 = T.alloc_fragment((8, 8, 4), T.float32)
            for i0, i1, i2 in T.Parallel(8, 8, 4):
                v44[i0, i1, i2] = v42[i0, i1, i2]
            for v43 in T.serial(0, 2):
                v46 = v26 * v18
                v47 = v28 * v18
                v48 = v30 * v17
                # v49 = ptr(arg0, _81)
                for i0, i1, i2 in T.Parallel(8, 8, 4):
                    v44[i0, i1, i2] = (T.max(v44[i0, i1, i2], (T.if_then_else(((T.if_then_else((T.if_then_else((((((0 + i0)))) + (v26) * 8 - (v33) >= 0), (-1), (((v37) + (T.cast(((((0 + i1)))), T.int32))) >= (v34)))), (-1), (((v38) + (T.cast(((((0 + i2)))), T.int32))) >= (arg4)))) ^ (-1)), arg0[((((v43) + (((((0 + i0)))) * (2))) + (v46)) + (((((v41) + (((((0 + i1)))) * (2))) + (v47)) + ((((((0 + i2)))) + (v48)) * (v31))) * (v36)))], 0))))
            for i0, i1, i2 in T.Parallel(8, 8, 4):
                v42[i0, i1, i2] = v44[i0, i1, i2]
        v50 = v26 * v16
        v51 = v28 * v16
        v52 = v30 * v17
        # v53 = ptr(arg1, _57)
        for i0, i1, i2 in T.Parallel(8, 8, 4):
            if ((T.if_then_else((T.if_then_else((((((0 + i0)))) + (v26) * 8 - (v33) >= 0), (-1), (((v37) + (T.cast(((((0 + i1)))), T.int32))) >= (v34)))), (-1), (((v38) + (T.cast(((((0 + i2)))), T.int32))) >= (arg4)))) ^ (-1)):
                arg1[((((((0 + i0)))) + (v50)) + (((((((0 + i1)))) + (v51)) + ((((((0 + i2)))) + (v52)) * (v35))) * (v33)))] = v42[i0, i1, i2]

_compiled_launch_hecbench_maxpool3d = None
def run(*args):
    global _compiled_launch_hecbench_maxpool3d
    if _compiled_launch_hecbench_maxpool3d is None:
        _compiled_launch_hecbench_maxpool3d = tilelang.compile(launch_hecbench_maxpool3d, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_maxpool3d(*args)

