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
        v8 = 0
        v9 = 2
        v10 = 1.0
        v11 = block_x
        v12 = T.cast(v11, T.int32)
        v13 = arg0 * arg1
        v14 = v13 * arg2
        v15 = T.cast(v14, T.int32)
        v16 = T.cast(arg2, T.int32)
        v17 = arg1 * arg2
        v18 = arg1 * v9
        v19 = v18 * arg2
        v20 = v11 * v7
        # v22 = ptr(arg3, _42)
        # v23 = ptr(arg3, _46)
        # v25 = ptr(arg4, _56)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v12) * 256 + (v15) - 1 >= 0):
                arg4[(((T.cast(((T.truncdiv((T.truncdiv(((v20) + (T.cast((0 + i0), T.int32))), (arg1))), (arg2))) * (v17)), T.int32)) + (T.cast(((T.truncmod((T.truncdiv(((v20) + (T.cast((0 + i0), T.int32))), (arg2))), (arg1))) * (arg2)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))) < (0)), ((T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))) + (v16)), (T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))))))] = ((T.if_then_else((-(0 + i0) - (v12) * 256 + (v15) - 1 >= 0), arg3[(((T.cast(((T.truncdiv((T.truncdiv(((v20) + (T.cast((0 + i0), T.int32))), (arg1))), (arg2))) * (v19)), T.int32)) + (T.cast(((T.truncmod((T.truncdiv(((v20) + (T.cast((0 + i0), T.int32))), (arg2))), (arg1))) * (arg2)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))) < (0)), ((T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))) + (v16)), (T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))))))], 0)) * ((1.0) / ((T.exp((-(T.if_then_else((-(0 + i0) - (v12) * 256 + (v15) - 1 >= 0), arg3[(((T.cast(((T.truncdiv((T.truncdiv(((v20) + (T.cast((0 + i0), T.int32))), (arg1))), (arg2))) * (v19)), T.int32)) + (T.cast((((T.truncmod((T.truncdiv(((v20) + (T.cast((0 + i0), T.int32))), (arg2))), (arg1))) + (arg1)) * (arg2)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))) < (0)), ((T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))) + (v16)), (T.truncmod((T.cast(((v20) + (T.cast((0 + i0), T.int32))), T.int32)), (v16))))))], 0))))) + (1.0))))

_compiled_launch_hecbench_master_glu_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_glu_f32
    if _compiled_launch_hecbench_master_glu_f32 is None:
        _compiled_launch_hecbench_master_glu_f32 = tilelang.compile(launch_hecbench_master_glu_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_glu_f32(*args)

