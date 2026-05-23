import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_scan2_block_addition_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32):
    v0 = 256
    v1 = arg2 // v0
    v2 = T.cast(v1, T.int32)
    with T.Kernel(v2, threads=256) as block_x:
        v3 = 256
        v4 = block_x
        v5 = T.cast(v4, T.int32)
        # v6 = ptr(arg0, v5)
        v7 = arg0[v5]
        v8 = v5 * v3
        # v9 = ptr(arg1, _7)
        for i0 in T.Parallel(256):
            arg1[((0 + i0) + (v8))] = ((arg1[((0 + i0) + (v8))]) + (v7))

_compiled_launch_hecbench_master_scan2_block_addition_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_scan2_block_addition_f32
    if _compiled_launch_hecbench_master_scan2_block_addition_f32 is None:
        _compiled_launch_hecbench_master_scan2_block_addition_f32 = tilelang.compile(launch_hecbench_master_scan2_block_addition_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_scan2_block_addition_f32(*args)

