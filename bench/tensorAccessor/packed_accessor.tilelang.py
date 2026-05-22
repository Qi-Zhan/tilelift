import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_tensor_accessor_packed(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int64, arg4: T.int64, arg5: T.int32):
    v0 = 255
    v1 = 256
    v2 = arg3 + v0
    v3 = T.truncdiv(v2, v1)
    v4 = T.reinterpret(T.cast(v3, T.uint32), T.int32)
    v5 = T.cast(v4, T.int32)
    with T.Kernel(v5, threads=256) as block_x:
        v6 = 256
        v7 = 0.0
        v8 = block_x
        v9 = T.cast(v8, T.int32)
        v10 = T.cast(arg3, T.int32)
        v11 = T.cast(arg4, T.int32)
        v12 = v9 * v6
        v15 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v15[i0] = (0.0)
        for v14 in T.serial(0, v11):
            # v16 = ptr(arg1, _16)
            # v17 = ptr(arg2, v14)
            for i0 in T.Parallel(256):
                v15[i0] = (T.if_then_else((((0 + i0) + (v12)) < (v10)), (v15[i0] + ((T.if_then_else((((0 + i0) + (v12)) < (v10)), arg1[((v14) + (((0 + i0) + (v12)) * (v11)))], 0)) * (T.if_then_else((((0 + i0) + (v12)) < (v10)), arg2[v14], 0)))), v15[i0]))
        # v19 = ptr(arg0, _7)
        for i0 in T.Parallel(256):
            if (((0 + i0) + (v12)) < (v10)):
                arg0[((0 + i0) + (v12))] = v15[i0]

_compiled_launch_hecbench_master_tensor_accessor_packed = None
def run(*args):
    global _compiled_launch_hecbench_master_tensor_accessor_packed
    if _compiled_launch_hecbench_master_tensor_accessor_packed is None:
        _compiled_launch_hecbench_master_tensor_accessor_packed = tilelang.compile(launch_hecbench_master_tensor_accessor_packed, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_tensor_accessor_packed(*args)

