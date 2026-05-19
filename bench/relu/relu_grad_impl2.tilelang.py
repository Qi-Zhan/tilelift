import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_relu_grad_impl2(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32):
    v0 = 2047
    v1 = 2048
    v2 = arg3 + v0
    v3 = T.truncdiv(v2, v1)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 2048
        v6 = 0.0
        v7 = block_x
        v8 = T.cast(v7, T.int32)
        v9 = T.cast(arg3, T.int32)
        v10 = v8 * v5
        # v11 = ptr(arg2, _6)
        # v12 = ptr(arg1, _6)
        # v14 = ptr(arg0, _6)
        for i0 in T.Parallel(2048):
            if (((0 + i0) + (v10)) < (v9)):
                arg2[((0 + i0) + (v10))] = (T.if_then_else(((T.if_then_else((((0 + i0) + (v10)) < (v9)), arg1[((0 + i0) + (v10))], 0)) > (0.0)), (T.if_then_else((((0 + i0) + (v10)) < (v9)), arg0[((0 + i0) + (v10))], 0)), (0.0)))

_compiled_launch_hecbench_master_relu_grad_impl2 = None
def run(*args):
    global _compiled_launch_hecbench_master_relu_grad_impl2
    if _compiled_launch_hecbench_master_relu_grad_impl2 is None:
        _compiled_launch_hecbench_master_relu_grad_impl2 = tilelang.compile(launch_hecbench_master_relu_grad_impl2, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_relu_grad_impl2(*args)

