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
    with T.Kernel(49, threads=512) as block_x:
        v0 = 7
        v1 = 127
        v2 = 10240
        v3 = 10880
        v4 = 10752
        v5 = 512
        v6 = 2048
        v7 = 128
        v8 = 0.0
        v9 = block_x
        v10 = T.cast(v9, T.int32)
        v11 = T.alloc_shared((11008,), T.float32)
        # v14 = ptr(v11, _20)
        # v16 = ptr(arg0, _26)
        for i0, i1, i2 in T.Parallel(128, 4, 4):
            v11[(((((((0 + i0))))) + ((((((0 + i1))))) * (128))) + (((((0 + i2)))) * (512)))] = (arg0[((((((((0 + i0))))) + ((((((0 + i1))))) * (128))) + ((v10) * (2048))) + (((((0 + i2)))) * (512)))])
        # v19 = ptr(v11, _33)
        # v20 = ptr(arg2, _31)
        for i0 in T.Parallel(512):
            v11[(((0 + i0) & (127)) + (10752))] = (arg2[((0 + i0) & (127))])
        # v22 = ptr(v11, _38)
        # v23 = ptr(arg3, _31)
        for i0 in T.Parallel(512):
            v11[(((0 + i0) & (127)) + (10880))] = (arg3[((0 + i0) & (127))])
        # v25 = ptr(v11, _43)
        for i0 in T.Parallel(512):
            v11[((0 + i0) + (10240))] = (0.0)
        for v27 in T.serial(0, 512, 64):
            for v28 in T.serial(0, 16):
                v29 = v28 * v5
                v30 = v27 * v7
                # v31 = ptr(arg1, _62)
                # v33 = ptr(v11, _66)
                v34 = T.alloc_fragment((512,), T.float32)
                T.copy(arg1[(v29 + v30):(v29 + v30) + 512], v34)
                T.copy(v34, v11[(v29 + 2048):(v29 + 2048) + 512])
            for v35 in T.serial(0, 64):
                # v38 = ptr(v11, _65)
                v39 = v35 * v7
                # v41 = ptr(v11, _72)
                for i0 in T.Parallel(512):
                    v11[((0 + i0) + (10240))] = ((v11[((0 + i0) + (10240))]) + ((v11[(((((0 + i0) >> (7)) * (512)) + (v27)) + (v35))]) * (v11[((((0 + i0) & (127)) + (v39)) + (2048))])))
        v42 = v10 * v5
        # v43 = ptr(arg4, _48)
        v44 = T.alloc_fragment((512,), T.float32)
        for i0 in T.Parallel(512):
            v44[i0] = ((v11[(((0 + i0) & (127)) + (10880))]) * (v11[((0 + i0) + (10240))])) + (v11[(((0 + i0) & (127)) + (10752))])
        for i0 in T.Parallel(512):
            arg4[((0 + i0) + (v42))] = (T.if_then_else((v44[i0] > (0.0)), v44[i0], (0.0)))

_compiled_launch_hecbench_master_resnet_kernel_512_one_128 = None
def run(*args):
    global _compiled_launch_hecbench_master_resnet_kernel_512_one_128
    if _compiled_launch_hecbench_master_resnet_kernel_512_one_128 is None:
        _compiled_launch_hecbench_master_resnet_kernel_512_one_128 = tilelang.compile(launch_hecbench_master_resnet_kernel_512_one_128, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_resnet_kernel_512_one_128(*args)

