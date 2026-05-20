import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_vadd_tv_elementwise_add(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32, arg4: T.int32):
    v0 = 16
    v1 = 256
    v2 = T.truncdiv(arg4, v1)
    v3 = T.truncdiv(arg3, v0)
    v4 = T.cast(v2, T.int32)
    v5 = T.cast(v3, T.int32)
    with T.Kernel(v4, v5, threads=128) as (block_x, block_y):
        v6 = 16
        v7 = 4
        v8 = 256
        v9 = 8
        v10 = block_x
        v11 = T.cast(v10, T.int32)
        v12 = block_y
        v13 = T.cast(v12, T.int32)
        v14 = T.cast(arg4, T.int32)
        # v19 = ptr(arg2, _44)
        # v20 = ptr(arg0, _44)
        # v21 = ptr(arg1, _44)
        for i0, i1, i2, i3 in T.Parallel(32, 4, 8, 4):
            arg2[(((((((((0 + i2)))))) + ((((((((0 + i0))))))) * (8))) + ((v11) * (256))) + ((((((((0 + i3))))) + ((((((((0 + i1))))))) * (4))) + ((v13) * (16))) * (v14)))] = ((arg0[(((((((((0 + i2)))))) + ((((((((0 + i0))))))) * (8))) + ((v11) * (256))) + ((((((((0 + i3))))) + ((((((((0 + i1))))))) * (4))) + ((v13) * (16))) * (v14)))]) + (arg1[(((((((((0 + i2)))))) + ((((((((0 + i0))))))) * (8))) + ((v11) * (256))) + ((((((((0 + i3))))) + ((((((((0 + i1))))))) * (4))) + ((v13) * (16))) * (v14)))]))

_compiled_launch_hecbench_master_vadd_tv_elementwise_add = None
def run(*args):
    global _compiled_launch_hecbench_master_vadd_tv_elementwise_add
    if _compiled_launch_hecbench_master_vadd_tv_elementwise_add is None:
        _compiled_launch_hecbench_master_vadd_tv_elementwise_add = tilelang.compile(launch_hecbench_master_vadd_tv_elementwise_add, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_vadd_tv_elementwise_add(*args)

