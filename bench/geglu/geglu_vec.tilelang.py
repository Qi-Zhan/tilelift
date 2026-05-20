import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_geglu_vec_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int64):
    v0 = 2
    v1 = arg2 * v0
    v2 = T.cast(v1, T.int32)
    with T.Kernel(v2, threads=160) as block_x:
        v3 = 5120
        v4 = 2
        v5 = 2560
        v6 = 1280
        v7 = 8
        v8 = 1.0
        v9 = 0.707106769
        v10 = 0.5
        v11 = block_x
        v12 = T.cast(v11, T.int32)
        # v16 = ptr(arg0, _25)
        # v19 = ptr(arg1, _34)
        # v20 = ptr(arg1, _37)
        v21 = T.alloc_fragment((160, 8, 2), T.float32)
        for i0, i1, i2 in T.Parallel(160, 8, 2):
            v21[i0, i1, i2] = arg1[((((((((((0 + i1))))) + ((((((0 + i0))))) * (8))) + (((((0 + i2)))) * (1280))) + ((v12) * (2560))) + ((T.truncdiv((v12), (2))) * (5120))) + (5120))]
        for i0, i1, i2 in T.Parallel(160, 8, 2):
            arg0[(((((((((0 + i0))))) * (8)) + (((((0 + i1)))))) + (((((0 + i2)))) * (1280))) + ((v12) * (2560)))] = ((arg1[(((((((((0 + i1))))) + ((((((0 + i0))))) * (8))) + (((((0 + i2)))) * (1280))) + ((v12) * (2560))) + ((T.truncdiv((v12), (2))) * (5120)))]) * ((v21[i0, i1, i2] * (0.5)) * ((T.erf((v21[i0, i1, i2] * (0.707106769)))) + (1.0))))

_compiled_launch_hecbench_master_geglu_vec_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_geglu_vec_f32
    if _compiled_launch_hecbench_master_geglu_vec_f32 is None:
        _compiled_launch_hecbench_master_geglu_vec_f32 = tilelang.compile(launch_hecbench_master_geglu_vec_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_geglu_vec_f32(*args)

