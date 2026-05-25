import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_geglu_vec_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int64):
    v0 = 2
    v1 = 5
    v2 = arg2 * v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=128) as block_x:
        v5 = 5120
        v6 = 5
        v7 = 2
        v8 = 2048
        v9 = 1024
        v10 = 8
        v11 = 1.0
        v12 = 0.707106769
        v13 = 0.5
        v14 = block_x
        v15 = T.cast(v14, T.int32)
        # v19 = ptr(arg0, _25)
        # v23 = ptr(arg1, _37)
        # v24 = ptr(arg1, _40)
        v25 = T.alloc_fragment((128, 8, 2), T.float32)
        for i0, i1, i2 in T.Parallel(128, 8, 2):
            v25[i0, i1, i2] = arg1[((((((((((0 + i1))))) + ((((((0 + i0))))) * (8))) + (((((0 + i2)))) * (1024))) + ((v15) * (2048))) + ((T.truncdiv((((((0 + i2)))) + ((v15) * (2))), (5))) * (5120))) + (5120))]
        for i0, i1, i2 in T.Parallel(128, 8, 2):
            arg0[(((((((((0 + i0))))) * (8)) + (((((0 + i1)))))) + (((((0 + i2)))) * (1024))) + ((v15) * (2048)))] = ((arg1[(((((((((0 + i1))))) + ((((((0 + i0))))) * (8))) + (((((0 + i2)))) * (1024))) + ((v15) * (2048))) + ((T.truncdiv((((((0 + i2)))) + ((v15) * (2))), (5))) * (5120)))]) * ((v25[i0, i1, i2] * (0.5)) * ((T.erf((v25[i0, i1, i2] * (0.707106769)))) + (1.0))))

_compiled_launch_hecbench_master_geglu_vec_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_geglu_vec_f32
    if _compiled_launch_hecbench_master_geglu_vec_f32 is None:
        _compiled_launch_hecbench_master_geglu_vec_f32 = tilelang.compile(launch_hecbench_master_geglu_vec_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_geglu_vec_f32(*args)

