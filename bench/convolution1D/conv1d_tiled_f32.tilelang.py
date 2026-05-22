import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_convolution1d_conv1d_tiled_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 1024
    v1 = T.truncdiv(arg3, v0)
    v2 = T.cast(v1, T.int32)
    with T.Kernel(v2, threads=1024) as block_x:
        v3 = -1
        v4 = -1024
        v5 = 1023
        v6 = 1024
        v7 = 2
        v8 = 0.0
        v9 = 1024
        v10 = block_x
        v11 = T.cast(v10, T.int32)
        v12 = T.cast(arg3, T.int32)
        v13 = T.truncdiv(arg4, v7)
        v14 = T.cast(v13, T.int32)
        v15 = v9 - v13
        v16 = T.cast(v15, T.int32)
        v17 = T.cast(arg4, T.int32)
        v18 = T.alloc_shared((1,), T.float32)
        v19 = v11 * v6
        # v22 = ptr(arg0, _19)
        v24 = v16 * v3
        # v25 = ptr(v18, _26)
        for i0 in T.Parallel(1024):
            if ((T.cast((0 + i0), T.int32)) >= (v15)):
                v18[((0 + i0) + (v24))] = (T.if_then_else((((0 + i0) + (v19)) <= (1023)), (0.0), (T.if_then_else(((T.cast((0 + i0), T.int32)) >= (v15)), arg0[(((0 + i0) + (v19)) + (-1024))], 0))))
        # v26 = ptr(arg0, _15)
        # v27 = ptr(v18, _31)
        v28 = T.alloc_fragment((1024,), T.float32)
        T.copy(arg0[v19:v19 + 1024], v28)
        T.copy(v28, v18[v14:v14 + 1024])
        # v30 = ptr(arg0, _36)
        # v31 = ptr(v18, _42)
        for i0 in T.Parallel(1024):
            if ((T.cast((0 + i0), T.int32)) < (v13)):
                v18[(((0 + i0) + (v14)) + (1024))] = (T.if_then_else(((v12) <= (((0 + i0) + (v19)) + (1024))), (0.0), (T.if_then_else(((T.cast((0 + i0), T.int32)) < (v13)), arg0[(((0 + i0) + (v19)) + (1024))], 0))))
        v33 = T.alloc_fragment((1024,), T.float32)
        for i0 in T.Parallel(1024):
            v33[i0] = (0.0)
        for v32 in T.serial(0, v17):
            # v34 = ptr(v18, _47)
            # v35 = ptr(arg2, v32)
            v36 = arg2[v32]
            for i0 in T.Parallel(1024):
                v33[i0] = (v33[i0] + ((v18[((0 + i0) + (v32))]) * (v36)))
        # v37 = ptr(arg1, _15)
        T.copy(v33, arg1[v19:v19 + 1024])

_compiled_launch_hecbench_master_convolution1d_conv1d_tiled_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution1d_conv1d_tiled_f32
    if _compiled_launch_hecbench_master_convolution1d_conv1d_tiled_f32 is None:
        _compiled_launch_hecbench_master_convolution1d_conv1d_tiled_f32 = tilelang.compile(launch_hecbench_master_convolution1d_conv1d_tiled_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution1d_conv1d_tiled_f32(*args)
