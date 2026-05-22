import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")
D4_0 = T.dynamic("D4_0")

@T.prim_func
def launch_hecbench_master_resnet_kernel_512_one_128(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.Tensor((D4_0,), T.float32)):
    with T.Kernel(49, threads=128) as block_x:
        v0 = 7
        v1 = 127
        v2 = 21
        v3 = 85
        v4 = -2048
        v5 = -512
        v6 = 4
        v7 = 10880
        v8 = 10752
        v9 = 2048
        v10 = 512
        v11 = 128
        v12 = 0.0
        v13 = block_x
        v14 = T.cast(v13, T.int32)
        v15 = v14 * v10
        # v16 = ptr(arg4, _5)
        # v26 = ptr(arg0, _32)
        # v28 = ptr(arg0, _49)
        # v31 = ptr(arg0, _65)
        v32 = T.alloc_fragment((512,), T.float32)
        for i0 in T.Parallel(512):
            v32[i0] = ((arg0[(((((((0 + i0) & (127)) + ((v14) * (2048))) + ((((((0 + i0) & (127)) // (128)) + (85)) // (4)) * (-512))) + (((((0 + i0) & (127)) + (10880)) // (512)) * (512))) + ((((((0 + i0) & (127)) + (10880)) // (512)) // (4)) * (-2048))) + (10880))]) * (arg0[(((((((0 + i0) & (127)) + (((0 + i0) >> (7)) * (128))) + ((v14) * (2048))) + (((((0 + i0) >> (7)) + (((0 + i0) & (127)) // (128))) // (4)) * (-512))) + (((((0 + i0) & (127)) + (((0 + i0) >> (7)) * (128))) // (512)) * (512))) + ((((((0 + i0) & (127)) + (((0 + i0) >> (7)) * (128))) // (512)) // (4)) * (-2048)))])) + (arg0[(((((((0 + i0) & (127)) + ((v14) * (2048))) + (((((0 + i0) & (127)) // (128)) // (4)) * (-512))) + ((((0 + i0) & (127)) // (512)) * (512))) + ((((((0 + i0) & (127)) // (512)) + (21)) // (4)) * (-2048))) + (10752))])
        for i0 in T.Parallel(512):
            arg4[((0 + i0) + (v15))] = (T.if_then_else((v32[i0] > (0.0)), v32[i0], (0.0)))

_compiled_launch_hecbench_master_resnet_kernel_512_one_128 = None
def run(*args):
    global _compiled_launch_hecbench_master_resnet_kernel_512_one_128
    if _compiled_launch_hecbench_master_resnet_kernel_512_one_128 is None:
        _compiled_launch_hecbench_master_resnet_kernel_512_one_128 = tilelang.compile(launch_hecbench_master_resnet_kernel_512_one_128, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_resnet_kernel_512_one_128(*args)

