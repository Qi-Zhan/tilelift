import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_concat_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32, arg6: T.int32):
    v0 = 255
    v1 = 256
    v2 = arg3 * arg4
    v3 = arg5 + arg6
    v4 = v2 * v3
    v5 = v4 + v0
    v6 = T.truncdiv(v5, v1)
    v7 = T.cast(v6, T.int32)
    with T.Kernel(v7, threads=256) as block_x:
        v8 = 256
        v9 = True
        v10 = 256
        v11 = 0
        v12 = block_x
        v13 = T.cast(v12, T.int32)
        v14 = arg3 * arg4
        v15 = arg5 + arg6
        v16 = v14 * v15
        v17 = T.cast(v16, T.int32)
        v18 = T.cast(arg4, T.int32)
        v19 = v12 * v10
        # v21 = ptr(arg0, _40)
        # v23 = ptr(arg1, _40)
        v24 = v13 * v8
        # v25 = ptr(arg2, _51)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v13) * 256 + (v17) - 1 >= 0):
                arg2[((0 + i0) + (v24))] = (T.if_then_else(((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) < (arg5)), (T.if_then_else(((-(0 + i0) - (v13) * 256 + (v17) - 1 >= 0) & ((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) < (arg5))), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) * (T.if_then_else(((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) < (arg5)), (arg5), (arg6)))) * (arg4)), T.int32)) + (T.cast(((T.if_then_else(((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) < (arg5)), (T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))), ((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) - (arg5)))) * (arg4)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)), (v18))) < (0)), ((T.truncmod((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)), (v18))) + (v18)), (T.truncmod((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)), (v18))))))], 0)), (T.if_then_else(((-(0 + i0) - (v13) * 256 + (v17) - 1 >= 0) & (((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) < (arg5)) != (True))), arg1[(((T.cast((((T.truncdiv((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) * (T.if_then_else(((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) < (arg5)), (arg5), (arg6)))) * (arg4)), T.int32)) + (T.cast(((T.if_then_else(((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) < (arg5)), (T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))), ((T.truncmod((T.truncdiv(((v19) + (T.cast((0 + i0), T.int32))), (arg4))), (v15))) - (arg5)))) * (arg4)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)), (v18))) < (0)), ((T.truncmod((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)), (v18))) + (v18)), (T.truncmod((T.cast(((v19) + (T.cast((0 + i0), T.int32))), T.int32)), (v18))))))], 0))))

_compiled_launch_hecbench_master_concat_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_concat_f32
    if _compiled_launch_hecbench_master_concat_f32 is None:
        _compiled_launch_hecbench_master_concat_f32 = tilelang.compile(launch_hecbench_master_concat_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_concat_f32(*args)

