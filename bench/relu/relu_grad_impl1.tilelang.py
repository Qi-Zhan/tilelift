import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_relu_grad_impl1(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32):
    v0 = 1
    v1 = 2
    v2 = 255
    v3 = 256
    v4 = arg3 + v0
    v5 = T.truncdiv(v4, v1)
    v6 = v5 + v2
    v7 = T.truncdiv(v6, v3)
    v8 = T.cast(v7, T.int32)
    with T.Kernel(v8, threads=256) as block_x:
        v9 = 512
        v10 = 0.0
        v11 = block_x
        v12 = T.cast(v11, T.int32)
        v13 = v12 * v9
        # v14 = ptr(arg2, _5)
        # v15 = ptr(arg1, _5)
        v16 = T.cast(arg3, T.int32)
        # v18 = ptr(arg0, _5)
        for i0 in T.Parallel(512):
            if (((0 + i0) + (v13)) < (v16)):
                arg2[((0 + i0) + (v13))] = (T.if_then_else(((T.if_then_else((((0 + i0) + (v13)) < (v16)), arg1[((0 + i0) + (v13))], 0)) > (0.0)), (T.if_then_else((((0 + i0) + (v13)) < (v16)), arg0[((0 + i0) + (v13))], 0)), (0.0)))

_compiled_launch_hecbench_master_relu_grad_impl1 = None
def run(*args):
    global _compiled_launch_hecbench_master_relu_grad_impl1
    if _compiled_launch_hecbench_master_relu_grad_impl1 is None:
        _compiled_launch_hecbench_master_relu_grad_impl1 = tilelang.compile(launch_hecbench_master_relu_grad_impl1, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_relu_grad_impl1(*args)

