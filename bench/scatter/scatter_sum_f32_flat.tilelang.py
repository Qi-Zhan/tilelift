import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_scatter_sum_f32_flat(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.int64), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32, arg6: T.int32):
    v0 = 256
    v1 = 255
    v2 = arg6 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 256
        v6 = 256
        v7 = block_x
        v8 = T.cast(v7, T.int32)
        v9 = T.cast(arg6, T.int32)
        v10 = arg3 * arg4
        v11 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg4, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v12 = v7 * v6
        v13 = v8 * v5
        # v14 = ptr(arg1, _16)
        v15 = T.alloc_fragment((256,), T.int64)
        for i0 in T.Parallel(256):
            if (((0 + i0) + (v13)) < (v9)):
                v15[i0] = arg1[((0 + i0) + (v13))]
            else:
                v15[i0] = 0
        # v16 = ptr(arg0, _16)
        # v17 = ptr(arg2, _30)
        for i0 in T.Parallel(256):
            if (((0 + i0) + (v13)) < (v9)):
                T.atomic_add(arg2[(((T.cast((T.truncmod(((v12) + (T.cast((0 + i0), T.int32))), (arg4))), T.int32)) + (T.cast((v15[i0] * (v11)), T.int32))) + (T.cast((((T.truncdiv(((v12) + (T.cast((0 + i0), T.int32))), (v10))) * (arg5)) * (arg4)), T.int32)))], (T.if_then_else((((0 + i0) + (v13)) < (v9)), arg0[((0 + i0) + (v13))], 0)), return_prev=False)

_compiled_launch_hecbench_master_scatter_sum_f32_flat = None
def run(*args):
    global _compiled_launch_hecbench_master_scatter_sum_f32_flat
    if _compiled_launch_hecbench_master_scatter_sum_f32_flat is None:
        _compiled_launch_hecbench_master_scatter_sum_f32_flat = tilelang.compile(launch_hecbench_master_scatter_sum_f32_flat, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_scatter_sum_f32_flat(*args)

