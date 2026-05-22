import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_softmax_online3_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32):
    v0 = T.cast(arg2, T.int32)
    with T.Kernel(v0, threads=256) as block_x:
        v1 = -1
        v2 = 255
        v3 = 256
        v4 = 1
        v5 = 0
        v6 = block_x
        v7 = T.cast(v6, T.int32)
        v8 = T.cast(arg3, T.int32)
        v9 = T.alloc_shared((1024,), T.float32)
        v10 = v8 < v5
        v11 = T.if_then_else(v10, v5, v8)
        v12 = v11 + v2
        v13 = T.truncdiv(v12, v3)
        # v14 = ptr(v9, v5)
        v15 = v9[v5]
        v16 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v16[i0] = v15
        for v17 in T.serial(v5, v13, v4):
            v18 = v17 * v3
            v19 = v7 * v8
            # v22 = ptr(arg1, _26)
            # v23 = ptr(arg0, _26)
            for i0 in T.Parallel(256):
                if (((0 + i0) + (v18)) < (v8)):
                    arg0[(((0 + i0) + (v19)) + ((T.truncdiv((((0 + i0) * (-1)) + ((0 + i0) + (v18))), (256))) * (256)))] = ((T.exp(((T.if_then_else((((0 + i0) + (v18)) < (v8)), arg1[(((0 + i0) + (v19)) + ((T.truncdiv((((0 + i0) * (-1)) + ((0 + i0) + (v18))), (256))) * (256)))], 0)) - v16[i0]))) * T.ieee_frcp(v16[i0]))

_compiled_launch_hecbench_master_softmax_online3_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_softmax_online3_f32
    if _compiled_launch_hecbench_master_softmax_online3_f32 is None:
        _compiled_launch_hecbench_master_softmax_online3_f32 = tilelang.compile(launch_hecbench_master_softmax_online3_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_softmax_online3_f32(*args)
