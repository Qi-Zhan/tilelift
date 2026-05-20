import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D3_0 = T.dynamic("D3_0")
D4_0 = T.dynamic("D4_0")

@T.prim_func
def launch_hecbench_master_glu_f32(arg0: T.int32, arg1: T.int32, arg2: T.int32, arg3: T.Tensor((D3_0,), T.float32), arg4: T.Tensor((D4_0,), T.float32)):
    v0 = 255
    v1 = 256
    v2 = arg0 * arg1
    v3 = v2 * arg2
    v4 = v3 + v0
    v5 = T.truncdiv(v4, v1)
    v6 = T.cast(v5, T.int32)
    with T.Kernel(v6, threads=256) as block_x:
        v7 = 256
        v8 = 256
        v9 = 0
        v10 = 2
        v11 = 1.0
        v12 = block_x
        v13 = T.cast(v12, T.int32)
        v14 = arg0 * arg1
        v15 = v14 * arg2
        v16 = T.cast(v15, T.int32)
        v17 = T.cast(arg2, T.int32)
        v18 = arg1 * arg2
        v19 = arg1 * v10
        v20 = v19 * arg2
        v21 = v12 * v8
        v23 = v13 * v7
        # v24 = ptr(arg3, _44)
        # v25 = ptr(arg3, _48)
        # v27 = ptr(arg4, _58)
        for i0 in T.Parallel(256):
            if (((0 + i0) + (v23)) < (v16)):
                arg4[(((T.cast(((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (arg1))), (arg2))) * (v18)), T.int32)) + (T.cast(((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (arg2))), (arg1))) * (arg2)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))) < (0)), ((T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))) + (v17)), (T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))))))] = ((T.if_then_else((((0 + i0) + (v23)) < (v16)), arg3[(((T.cast(((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (arg1))), (arg2))) * (v20)), T.int32)) + (T.cast(((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (arg2))), (arg1))) * (arg2)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))) < (0)), ((T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))) + (v17)), (T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))))))], 0)) * ((1.0) * T.ieee_frcp(((T.exp((-(T.if_then_else((((0 + i0) + (v23)) < (v16)), arg3[(((T.cast(((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (arg1))), (arg2))) * (v20)), T.int32)) + (T.cast((((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (arg2))), (arg1))) + (arg1)) * (arg2)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))) < (0)), ((T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))) + (v17)), (T.truncmod((T.cast(((v21) + (T.cast((0 + i0), T.int32))), T.int32)), (v17))))))], 0))))) + (1.0)))))

_compiled_launch_hecbench_master_glu_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_glu_f32
    if _compiled_launch_hecbench_master_glu_f32 is None:
        _compiled_launch_hecbench_master_glu_f32 = tilelang.compile(launch_hecbench_master_glu_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_glu_f32(*args)

