import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_silu_backward(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int64):
    v0 = 256
    v1 = 255
    v2 = arg3 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.reinterpret(T.cast(v3, T.uint32), T.int32)
    v5 = T.cast(v4, T.int32)
    with T.Kernel(v5, threads=256) as block_x:
        v6 = 256
        v7 = 1.0
        v8 = block_x
        v9 = T.cast(v8, T.int32)
        v10 = T.cast(arg3, T.int32)
        v11 = v9 * v6
        # v12 = ptr(arg0, _9)
        # v13 = ptr(arg1, _9)
        v14 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v9) * 256 + (v10) - 1 >= 0):
                v14[i0] = arg1[((0 + i0) + (v11))]
            else:
                v14[i0] = 0
        v15 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v15[i0] = T.exp((-v14[i0]))
        v17 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v17[i0] = v15[i0] + (1.0)
        # v18 = ptr(arg2, _9)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v9) * 256 + (v10) - 1 >= 0):
                arg2[((0 + i0) + (v11))] = ((T.if_then_else((-(0 + i0) - (v9) * 256 + (v10) - 1 >= 0), arg0[((0 + i0) + (v11))], 0)) * ((((v14[i0] * v15[i0]) / v17[i0]) + (1.0)) / v17[i0]))

_compiled_launch_hecbench_master_silu_backward = None
def run(*args):
    global _compiled_launch_hecbench_master_silu_backward
    if _compiled_launch_hecbench_master_silu_backward is None:
        _compiled_launch_hecbench_master_silu_backward = tilelang.compile(launch_hecbench_master_silu_backward, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_silu_backward(*args)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

