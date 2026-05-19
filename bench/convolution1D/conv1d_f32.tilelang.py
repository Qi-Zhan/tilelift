import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_convolution1d_conv1d_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 1024
    v1 = T.truncdiv(arg3, v0)
    v2 = T.cast(v1, T.int32)
    with T.Kernel(v2, threads=1024) as block_x:
        v3 = 1024
        v4 = -1
        v5 = 0.0
        v6 = 2
        v7 = block_x
        v8 = T.cast(v7, T.int32)
        v9 = T.cast(arg3, T.int32)
        v10 = T.truncdiv(arg4, v6)
        v11 = T.cast(v10, T.int32)
        v12 = T.cast(arg4, T.int32)
        v15 = T.alloc_fragment((1024,), T.float32)
        for i0 in T.Parallel(1024):
            v15[i0] = (0.0)
        for v14 in T.serial(0, v12):
            v16 = v11 * v4
            v17 = v8 * v3
            # v18 = ptr(arg0, _24)
            # v19 = ptr(arg2, v14)
            for i0 in T.Parallel(1024):
                v15[i0] = (v15[i0] + (T.if_then_else((((v14) + (0 + i0) + (v8) * 1024 - (v11) >= 0) and (-(v14) - (0 + i0) - (v8) * 1024 + (v11) + (v9) - 1 >= 0)), ((T.if_then_else((((v14) + (0 + i0) + (v8) * 1024 - (v11) >= 0) and (-(v14) - (0 + i0) - (v8) * 1024 + (v11) + (v9) - 1 >= 0)), arg0[((((v14) + (0 + i0)) + (v16)) + (v17))], 0)) * (T.if_then_else((((v14) + (0 + i0) + (v8) * 1024 - (v11) >= 0) and (-(v14) - (0 + i0) - (v8) * 1024 + (v11) + (v9) - 1 >= 0)), arg2[v14], 0))), (0.0))))
        v21 = v8 * v3
        # v22 = ptr(arg1, _11)
        T.copy(v15, arg1[v21:v21 + 1024])

_compiled_launch_hecbench_master_convolution1d_conv1d_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution1d_conv1d_f32
    if _compiled_launch_hecbench_master_convolution1d_conv1d_f32 is None:
        _compiled_launch_hecbench_master_convolution1d_conv1d_f32 = tilelang.compile(launch_hecbench_master_convolution1d_conv1d_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution1d_conv1d_f32(*args)

