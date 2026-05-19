import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")

@T.prim_func
def launch_hecbench_master_adam_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.int32, arg5: T.int32):
    v0 = 256
    v1 = 255
    v2 = arg4 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 256
        v6 = 0.100000024
        v7 = 9.99987125E-4
        v8 = 1.0
        v9 = 0.5
        v10 = 0.00100000005
        v11 = 256.0
        v12 = 9.99999993E-9
        v13 = 0.999000012
        v14 = 0.899999976
        v15 = block_x
        v16 = T.cast(v15, T.int32)
        v17 = T.cast(arg4, T.int32)
        v18 = T.cast(arg5, T.int32)
        v19 = v16 * v5
        # v20 = ptr(arg3, _10)
        # v21 = ptr(arg1, _10)
        # v22 = ptr(arg2, _10)
        # v23 = ptr(arg0, _10)
        v25 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v25[i0] = (T.if_then_else((-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0), arg1[((0 + i0) + (v19))], 0))
        v26 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v26[i0] = (T.if_then_else((-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0), arg2[((0 + i0) + (v19))], 0))
        v27 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v27[i0] = (T.if_then_else((-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0), arg0[((0 + i0) + (v19))], 0))
        for v24 in T.serial(1, (v18 + 1)):
            v28 = T.cast(v24, T.int32)
            v30 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v30[i0] = (T.if_then_else((-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0), arg3[((0 + i0) + (v19))], 0)) / (256.0)
            v33 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v33[i0] = T.if_then_else((-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0), ((v25[i0] * (0.899999976)) + (v30[i0] * (0.100000024))), v25[i0])
            v36 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v36[i0] = (v26[i0] * (0.999000012)) + ((v30[i0] * (9.99987125E-4)) * v30[i0])
            v37 = T.cast(v28, T.float32)
            v38 = T.exp(v37 * T.log(v14))
            v39 = v8 - v38
            v40 = T.exp(v37 * T.log(v13))
            v41 = v8 - v40
            for i0 in T.Parallel(256):
                v25[i0] = v33[i0]
            for i0 in T.Parallel(256):
                v26[i0] = (T.if_then_else((-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0), v36[i0], v26[i0]))
            for i0 in T.Parallel(256):
                v27[i0] = (T.if_then_else((-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0), (v27[i0] - ((((v33[i0] / (v39)) / (T.sqrt(((v36[i0] / (v41)) + (9.99999993E-9))))) + (v27[i0] * (0.5))) * (0.00100000005))), v27[i0]))
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0):
                arg1[((0 + i0) + (v19))] = v25[i0]
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0):
                arg2[((0 + i0) + (v19))] = v26[i0]
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v16) * 256 + (v17) - 1 >= 0):
                arg0[((0 + i0) + (v19))] = v27[i0]

_compiled_launch_hecbench_master_adam_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_adam_f32
    if _compiled_launch_hecbench_master_adam_f32 is None:
        _compiled_launch_hecbench_master_adam_f32 = tilelang.compile(launch_hecbench_master_adam_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_adam_f32(*args)

