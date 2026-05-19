import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")

@T.prim_func
def launch_hecbench_master_nonzero_write_indices_i64_scalar_dims(arg0: T.Tensor((D0_0,), T.int64), arg1: T.int64, arg2: T.int64, arg3: T.int64):
    v0 = 255
    v1 = 256
    v2 = arg1 + v0
    v3 = T.truncdiv(v2, v1)
    v4 = T.reinterpret(T.cast(v3, T.uint32), T.int32)
    v5 = T.cast(v4, T.int32)
    with T.Kernel(v5, threads=256) as block_x:
        v6 = 256
        v7 = block_x
        v8 = T.cast(v7, T.int32)
        v9 = T.cast(arg1, T.int32)
        v10 = v8 * v6
        # v11 = ptr(arg0, _9)
        # v12 = ptr(arg0, _15)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0):
                arg0[(((0 + i0) + (v9)) + (v10))] = (T.truncmod((T.if_then_else((-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0), arg0[((0 + i0) + (v10))], 0)), (arg3)))
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0):
                arg0[((0 + i0) + (v10))] = (T.truncmod((T.truncdiv((T.if_then_else((-(0 + i0) - (v8) * 256 + (v9) - 1 >= 0), arg0[((0 + i0) + (v10))], 0)), (arg3))), (arg2)))

_compiled_launch_hecbench_master_nonzero_write_indices_i64_scalar_dims = None
def run(*args):
    global _compiled_launch_hecbench_master_nonzero_write_indices_i64_scalar_dims
    if _compiled_launch_hecbench_master_nonzero_write_indices_i64_scalar_dims is None:
        _compiled_launch_hecbench_master_nonzero_write_indices_i64_scalar_dims = tilelang.compile(launch_hecbench_master_nonzero_write_indices_i64_scalar_dims, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_nonzero_write_indices_i64_scalar_dims(*args)

