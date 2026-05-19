import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_qkv_add_bias_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32, arg4: T.int32):
    with T.Kernel(36864, threads=256) as block_x:
        v0 = 9437183
        v1 = 256
        v2 = 0
        v3 = 256
        v4 = 2304
        v5 = block_x
        v6 = T.cast(v5, T.int32)
        v7 = v5 * v3
        v10 = v6 * v1
        # v12 = ptr(arg1, _13)
        # v13 = ptr(arg0, _16)
        for i0 in T.Parallel(256):
            if (((0 + i0) + (v10)) <= (9437183)):
                arg0[((0 + i0) + (v10))] = ((T.if_then_else((((0 + i0) + (v10)) <= (9437183)), arg0[((0 + i0) + (v10))], 0)) + (T.if_then_else((((0 + i0) + (v10)) <= (9437183)), arg1[(T.if_then_else(((T.truncmod((T.cast(((v7) + (T.cast((0 + i0), T.int32))), T.int32)), (2304))) < (0)), ((T.truncmod((T.cast(((v7) + (T.cast((0 + i0), T.int32))), T.int32)), (2304))) + (2304)), (T.truncmod((T.cast(((v7) + (T.cast((0 + i0), T.int32))), T.int32)), (2304)))))], 0)))

_compiled_launch_hecbench_master_qkv_add_bias_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_qkv_add_bias_f32
    if _compiled_launch_hecbench_master_qkv_add_bias_f32 is None:
        _compiled_launch_hecbench_master_qkv_add_bias_f32 = tilelang.compile(launch_hecbench_master_qkv_add_bias_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_qkv_add_bias_f32(*args)

