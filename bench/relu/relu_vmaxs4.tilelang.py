import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_relu_vmaxs4(arg0: T.int32, arg1: T.Tensor((D1_0,), T.int32), arg2: T.Tensor((D2_0,), T.int32)):
    v0 = 256
    v1 = 255
    v2 = arg0 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 256
        v6 = 24
        v7 = 16
        v8 = 8
        v9 = 0
        v10 = -256
        v11 = 128
        v12 = 255
        v13 = block_x
        v14 = T.cast(v13, T.int32)
        v15 = T.cast(arg0, T.int32)
        v16 = v14 * v5
        # v17 = ptr(arg1, _9)
        # v25 = ptr(arg2, _9)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0):
                arg2[((0 + i0) + (v16))] = (((((T.if_then_else(((T.if_then_else((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) & (255)) >= (128)), (((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) & (255)) + (-256)), ((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) & (255)))) > (0)), (T.if_then_else((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) & (255)) >= (128)), (((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) & (255)) + (-256)), ((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) & (255)))), (0))) & (255)) | (((T.if_then_else(((T.if_then_else(((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (8)) & (255)) >= (128)), ((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (8)) & (255)) + (-256)), (((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (8)) & (255)))) > (0)), (T.if_then_else(((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (8)) & (255)) >= (128)), ((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (8)) & (255)) + (-256)), (((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (8)) & (255)))), (0))) & (255)) << (8))) | (((T.if_then_else(((T.if_then_else(((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (16)) & (255)) >= (128)), ((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (16)) & (255)) + (-256)), (((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (16)) & (255)))) > (0)), (T.if_then_else(((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (16)) & (255)) >= (128)), ((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (16)) & (255)) + (-256)), (((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (16)) & (255)))), (0))) & (255)) << (16))) | (((T.if_then_else(((T.if_then_else(((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (24)) & (255)) >= (128)), ((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (24)) & (255)) + (-256)), (((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (24)) & (255)))) > (0)), (T.if_then_else(((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (24)) & (255)) >= (128)), ((((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (24)) & (255)) + (-256)), (((T.if_then_else((-(0 + i0) - (v14) * 256 + (v15) - 1 >= 0), arg1[((0 + i0) + (v16))], 0)) >> (24)) & (255)))), (0))) & (255)) << (24)))

_compiled_launch_hecbench_master_relu_vmaxs4 = None
def run(*args):
    global _compiled_launch_hecbench_master_relu_vmaxs4
    if _compiled_launch_hecbench_master_relu_vmaxs4 is None:
        _compiled_launch_hecbench_master_relu_vmaxs4 = tilelang.compile(launch_hecbench_master_relu_vmaxs4, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_relu_vmaxs4(*args)

