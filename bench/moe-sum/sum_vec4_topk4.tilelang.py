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
        v1 = 49152
        v2 = 12288
        v3 = 4096
        v4 = 4
        v5 = block_x
        v6 = T.cast(v5, T.int32)
        for v7 in T.serial(0, 3):
            v9 = v7 * v3
            v10 = v6 * v2
            # v15 = ptr(arg1, _33)
            v16 = T.alloc_fragment((1024, 4, 4), T.float32)
            for i0, i1, i2 in T.Parallel(1024, 4, 4):
                v16[i0, i1, i2] = arg1[(((((((((0 + i0)))) * (4)) + ((((0 + i1))))) + (((((0 + i2)))) * (12288))) + ((v6) * (49152))) + ((v7) * (4096)))]
            v17 = T.alloc_fragment((1024, 4), T.float32)
            T.annotate_layout({v16: TL.Fragment([1024, 4, 4], forward_fn=lambda p, q, r: (p % 1024, ((p // 1024) * 4 + q) * 4 + r)), v17: TL.Fragment([1024, 4], forward_fn=lambda p, q: (p % 1024, (p // 1024) * 4 + q))})
            T.reduce_sum(v16, v17, dim=2, clear=True)
            # v18 = ptr(arg0, _40)
            T.copy(v17, T.Tensor((T.ceildiv(D0_0, 4), 4), T.float32, arg0.data)[(((v9 + v10)) // 4):(((v9 + v10)) // 4) + 1024, (((v9 + v10)) % 4):(((v9 + v10)) % 4) + 4])

_compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32
    if _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 is None:
        _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32 = tilelang.compile(launch_hecbench_master_moe_sum_vec4_topk4_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_moe_sum_vec4_topk4_f32(*args)

