import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_moe_sum_topk4_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32):
    v0 = T.cast(arg3, T.int32)
    with T.Kernel(v0, threads=1024) as block_x:
        v1 = 12288
        v2 = 49152
        v3 = 12288
        v4 = 1024
        v5 = 0.0
        v6 = block_x
        v7 = T.cast(v6, T.int32)
        v8 = T.cast(T.cast(T.reinterpret(T.cast(v6, T.uint32), T.int32), T.uint32), T.uint64)
        v9 = v8 * v2
        for v10 in T.serial(0, 12):
            v11 = v10 * v4
            v14 = T.alloc_fragment((1024,), T.float32)
            for i0 in T.Parallel(1024):
                v14[i0] = (0.0)
            for v13 in T.serial(0, 4):
                v15 = T.cast(v13, T.int32)
                v16 = v15 * v3
                v17 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v16, T.uint32), T.int32), T.uint32), T.int32), T.int64)
                v18 = v9 + v17
                # v19 = ptr(arg1, _22)
                for i0 in T.Parallel(1024):
                    v14[i0] = (v14[i0] + (arg1[(T.cast(((v18) + (T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.cast(((0 + i0) + (v11)), T.int32)), T.uint32), T.int32), T.uint32), T.int32), T.int64))), T.int32))]))
            v20 = v7 * v1
            # v21 = ptr(arg0, _14)
            T.copy(v14, arg0[(v11 + v20):(v11 + v20) + 1024])

_compiled_launch_hecbench_master_moe_sum_topk4_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_moe_sum_topk4_f32
    if _compiled_launch_hecbench_master_moe_sum_topk4_f32 is None:
        _compiled_launch_hecbench_master_moe_sum_topk4_f32 = tilelang.compile(launch_hecbench_master_moe_sum_topk4_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_moe_sum_topk4_f32(*args)

