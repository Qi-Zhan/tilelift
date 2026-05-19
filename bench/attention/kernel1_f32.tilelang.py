import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")

@T.prim_func
def launch_hecbench_master_attention_kernel1_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.int32, arg5: T.int32):
    v0 = 256
    v1 = 255
    v2 = arg4 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 256
        v6 = 0.0
        v7 = 0
        v8 = block_x
        v9 = T.cast(v8, T.int32)
        v10 = T.cast(arg4, T.int32)
        v11 = T.cast(arg5, T.int32)
        v14 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v14[i0] = (0.0)
        for v13 in T.serial(0, v11):
            v15 = v9 * v5
            # v16 = ptr(arg0, _24)
            # v17 = ptr(arg1, v13)
            for i0 in T.Parallel(256):
                v14[i0] = (v14[i0] + ((T.if_then_else((-(0 + i0) - (v9) * 256 + (v10) - 1 >= 0), arg0[((v13) + (((0 + i0) + (v15)) * (v11)))], 0)) * (T.if_then_else((-(0 + i0) - (v9) * 256 + (v10) - 1 >= 0), arg1[v13], 0))))
        v19 = v9 * v5
        # v20 = ptr(arg2, _12)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v9) * 256 + (v10) - 1 >= 0):
                arg2[((0 + i0) + (v19))] = v14[i0]
        # v21 = ptr(arg3, v7)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v9) * 256 + (v10) - 1 >= 0):
                T.atomic_add(arg3[v7], (T.__exp(v14[i0])), return_prev=False)

_compiled_launch_hecbench_master_attention_kernel1_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_attention_kernel1_f32
    if _compiled_launch_hecbench_master_attention_kernel1_f32 is None:
        _compiled_launch_hecbench_master_attention_kernel1_f32 = tilelang.compile(launch_hecbench_master_attention_kernel1_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_attention_kernel1_f32(*args)

