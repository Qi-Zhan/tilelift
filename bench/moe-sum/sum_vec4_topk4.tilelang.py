import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_moe_sum_vec4_topk4_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32):
    v0 = T.cast(arg3, T.int32)
    with T.Kernel(v0, threads=1024) as block_x:
        v1 = 12288
        v2 = 4096
        v3 = 4
        v4 = 12288
        v5 = 3072
        v6 = 1024
        v7 = 4
        v8 = 0.0
        v9 = block_x
        v10 = T.cast(v9, T.int32)
        v11 = T.cast(T.cast(T.reinterpret(T.cast(v9, T.uint32), T.int32), T.uint32), T.uint64)
        v12 = v11 * v4
        for v13 in T.serial(0, 3):
            v14 = v13 * v6
            v17 = v13 * v2
            v18 = v10 * v1
            v20 = T.alloc_fragment((1024, 4), T.float32)
            for i0, i1 in T.Parallel(1024, 4):
                v20[i0, i1] = (((0.0)))
            for v19 in T.serial(0, 4):
                v21 = T.cast(v19, T.int32)
                v22 = v21 * v5
                v23 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v22, T.uint32), T.int32), T.uint32), T.int32), T.int64)
                v24 = v12 + v23
                # v26 = ptr(arg1, _43)
                for i0, i1 in T.Parallel(1024, 4):
                    v20[i0, i1] = (v20[i0, i1] + (arg1[((((T.cast((((v24) + (T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast((T.cast(((0 + i0) + (v14)), T.int32)), T.uint32), T.int32), T.uint32), T.int32), T.int64))) * (4)), T.int32)))) + (((0 + i1))))]))
            # v27 = ptr(arg0, _27)
            T.copy(v20, T.Tensor((T.ceildiv(D0_0, 4), 4), T.float32, arg0.data)[(((v17 + v18)) // 4):(((v17 + v18)) // 4) + 1024, (((v17 + v18)) % 4):(((v17 + v18)) % 4) + 4])

_compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32
    if _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 is None:
        _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 = tilelang.compile(launch_hecbench_master_moe_sum_vec4_topk4_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32(*args)

