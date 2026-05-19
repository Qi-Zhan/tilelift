import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_geglu_scalar_repaired(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int64):
    v0 = 1280
    v1 = 256
    v2 = 255
    v3 = arg2 * v0
    v4 = v3 + v2
    v5 = T.truncdiv(v4, v1)
    v6 = T.reinterpret(T.cast(v5, T.uint32), T.int32)
    v7 = T.cast(v6, T.int32)
    with T.Kernel(v7, threads=256) as block_x:
        v8 = 1280
        v9 = 256
        v10 = 1.0
        v11 = 0.5
        v12 = 0.707106769
        v13 = block_x
        v14 = T.cast(v13, T.int32)
        v15 = T.cast(arg2, T.int32)
        v16 = v14 * v9
        # v18 = ptr(arg1, _13)
        # v19 = ptr(arg1, _16)
        v20 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v14) * 256 + (v15) * 1280 - 1 >= 0):
                v20[i0] = arg1[((((0 + i0) + (v16)) + ((T.truncdiv(((0 + i0) + (v16)), (1280))) * (1280))) + (1280))]
            else:
                v20[i0] = 0
        # v24 = ptr(arg0, _9)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v14) * 256 + (v15) * 1280 - 1 >= 0):
                arg0[((0 + i0) + (v16))] = ((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) * 1280 - 1 >= 0), arg1[(((0 + i0) + (v16)) + ((T.truncdiv(((0 + i0) + (v16)), (1280))) * (1280)))], 0)) * ((v20[i0] * (0.5)) * ((T.erf((v20[i0] * (0.707106769)))) + (1.0))))

_compiled_launch_hecbench_master_geglu_scalar_repaired = None
def run(*args):
    global _compiled_launch_hecbench_master_geglu_scalar_repaired
    if _compiled_launch_hecbench_master_geglu_scalar_repaired is None:
        _compiled_launch_hecbench_master_geglu_scalar_repaired = tilelang.compile(launch_hecbench_master_geglu_scalar_repaired, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_geglu_scalar_repaired(*args)

