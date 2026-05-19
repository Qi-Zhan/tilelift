import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")
D4_0 = T.dynamic("D4_0")
D5_0 = T.dynamic("D5_0")

@T.prim_func
def launch_hecbench_master_rotary_f32_direct(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.Tensor((D4_0,), T.float32), arg5: T.Tensor((D5_0,), T.float32), arg6: T.int64):
    v0 = 256
    v1 = 255
    v2 = arg6 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.reinterpret(T.cast(v3, T.uint32), T.int32)
    v5 = T.cast(v4, T.int32)
    with T.Kernel(v5, threads=256) as block_x:
        v6 = 256
        v7 = block_x
        v8 = T.cast(v7, T.int32)
        v9 = T.cast(arg6, T.int32)
        v10 = v8 * v6
        # v11 = ptr(arg2, _9)
        v12 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0):
                v12[i0] = arg2[((0 + i0) + (v10))]
            else:
                v12[i0] = 0
        # v13 = ptr(arg3, _9)
        v14 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0):
                v14[i0] = arg3[((0 + i0) + (v10))]
            else:
                v14[i0] = 0
        # v15 = ptr(arg4, _9)
        v16 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0):
                v16[i0] = arg4[((0 + i0) + (v10))]
            else:
                v16[i0] = 0
        # v17 = ptr(arg5, _9)
        v18 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0):
                v18[i0] = arg5[((0 + i0) + (v10))]
            else:
                v18[i0] = 0
        # v19 = ptr(arg0, _9)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0):
                arg0[((0 + i0) + (v10))] = ((v12[i0] * v16[i0]) - (v14[i0] * v18[i0]))
        # v20 = ptr(arg1, _9)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0):
                arg1[((0 + i0) + (v10))] = ((v12[i0] * v18[i0]) + (v14[i0] * v16[i0]))

_compiled_launch_hecbench_master_rotary_f32_direct = None
def run(*args):
    global _compiled_launch_hecbench_master_rotary_f32_direct
    if _compiled_launch_hecbench_master_rotary_f32_direct is None:
        _compiled_launch_hecbench_master_rotary_f32_direct = tilelang.compile(launch_hecbench_master_rotary_f32_direct, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_rotary_f32_direct(*args)

