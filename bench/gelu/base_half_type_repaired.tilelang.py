import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_gelu_base_half_type_repaired(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.int32, arg3: T.int32, arg4: T.int32):
    v0 = T.cast(arg3, T.int32)
    v1 = T.cast(arg2, T.int32)
    with T.Kernel(v0, v1, threads=512) as (block_x, block_y):
        v2 = 5184
        v3 = 512
        v4 = 5695
        v5 = -1
        v6 = 0.5
        v7 = 1.0
        v8 = 0.797884583
        v9 = 0.0447149985
        v10 = block_x
        v11 = T.cast(v10, T.int32)
        v12 = block_y
        v13 = T.cast(v12, T.int32)
        v14 = T.cast(arg3, T.int32)
        for v15 in T.serial(0, 11):
            v19 = v15 * v3
            v20 = v11 * v2
            v21 = v13 * v14
            v22 = v21 * v2
            # v23 = ptr(arg0, _23)
            # v24 = ptr(arg1, _16)
            v25 = T.alloc_fragment((512,), T.float32)
            for i0 in T.Parallel(512):
                v25[i0] = T.cast(((T.if_then_else(((v15) < (T.truncdiv((((0 + i0) * (-1)) + (5695)), (512)))), arg0[((((0 + i0) + (v19)) + (v20)) + (v22))], 0)) + (T.if_then_else(((v15) < (T.truncdiv((((0 + i0) * (-1)) + (5695)), (512)))), arg1[((0 + i0) + (v19))], 0))), T.float32)
            for i0 in T.Parallel(512):
                if ((v15) < (T.truncdiv((((0 + i0) * (-1)) + (5695)), (512)))):
                    arg0[((((0 + i0) + (v19)) + (v20)) + (v22))] = (T.cast(((v25[i0] * (0.5)) * ((T.tanh(((v25[i0] + (((v25[i0] * (0.0447149985)) * v25[i0]) * v25[i0])) * (0.797884583)))) + (1.0))), T.float16))

_compiled_launch_hecbench_master_gelu_base_half_type_repaired = None
def run(*args):
    global _compiled_launch_hecbench_master_gelu_base_half_type_repaired
    if _compiled_launch_hecbench_master_gelu_base_half_type_repaired is None:
        _compiled_launch_hecbench_master_gelu_base_half_type_repaired = tilelang.compile(launch_hecbench_master_gelu_base_half_type_repaired, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_gelu_base_half_type_repaired(*args)

