import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")

@T.prim_func
def launch_hecbench_master_softmax_naive_f32(arg0: T.int32, arg1: T.int32, arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32)):
    v0 = 256
    v1 = 255
    v2 = arg0 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 256
        v6 = 0.0
        v7 = block_x
        v8 = T.cast(v7, T.int32)
        v9 = T.cast(arg1, T.int32)
        v10 = T.cast(arg0, T.int32)
        v11 = v8 * v5
        # v12 = ptr(arg2, _11)
        v14 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v14[i0] = (T.if_then_else((((0 + i0) + (v11)) < (v10)), arg2[(((0 + i0) + (v11)) * (v9))], 0))
        for v13 in T.serial(0, v9):
            # v15 = ptr(arg2, _18)
            for i0 in T.Parallel(256):
                v14[i0] = (T.if_then_else((((0 + i0) + (v11)) < (v10)), (T.max(v14[i0], (T.if_then_else((((0 + i0) + (v11)) < (v10)), arg2[((v13) + (((0 + i0) + (v11)) * (v9)))], 0)))), v14[i0]))
        v18 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v18[i0] = (0.0)
        for v17 in T.serial(0, v9):
            # v19 = ptr(arg2, _18)
            for i0 in T.Parallel(256):
                v18[i0] = (T.if_then_else((((0 + i0) + (v11)) < (v10)), (v18[i0] + (T.exp(((T.if_then_else((((0 + i0) + (v11)) < (v10)), arg2[((v17) + (((0 + i0) + (v11)) * (v9)))], 0)) - v14[i0])))), v18[i0]))
        for v20 in T.serial(0, v9):
            # v21 = ptr(arg2, _18)
            # v22 = ptr(arg3, _18)
            for i0 in T.Parallel(256):
                if (((0 + i0) + (v11)) < (v10)):
                    arg3[((v20) + (((0 + i0) + (v11)) * (v9)))] = ((T.exp(((T.if_then_else((((0 + i0) + (v11)) < (v10)), arg2[((v20) + (((0 + i0) + (v11)) * (v9)))], 0)) - v14[i0]))) * T.ieee_frcp(v18[i0]))

_compiled_launch_hecbench_master_softmax_naive_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_softmax_naive_f32
    if _compiled_launch_hecbench_master_softmax_naive_f32 is None:
        _compiled_launch_hecbench_master_softmax_naive_f32 = tilelang.compile(launch_hecbench_master_softmax_naive_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_softmax_naive_f32(*args)

