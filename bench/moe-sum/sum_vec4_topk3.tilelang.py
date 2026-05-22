import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_moe_sum_vec4_topk3_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32):
    v0 = T.cast(arg3, T.int32)
    with T.Kernel(v0, threads=1024) as block_x:
        v1 = 3
        v2 = 36864
        v3 = 12288
        v4 = 4096
        v5 = 4
        v6 = 0.0
        v7 = block_x
        v8 = T.cast(v7, T.int32)
        for v9 in T.serial(0, 3):
            v11 = v9 * v4
            v12 = v8 * v3
            # v17 = ptr(arg1, _33)
            v20 = T.alloc_fragment((1024, 4, 4), T.float32)
            for i0, i1, i2 in T.Parallel(1024, 4, 4):
                if (((((0 + i2)))) < (3)):
                    v20[i0, i1, i2] = arg1[(((((((((0 + i0)))) * (4)) + ((((0 + i1))))) + (((((0 + i2)))) * (12288))) + ((v8) * (36864))) + ((v9) * (4096)))]
                else:
                    v20[i0, i1, i2] = (0.0)
            v21 = T.alloc_fragment((1024, 4, 4), T.float32)
            for i0, i1, i2 in T.Parallel(1024, 4, 4):
                v21[i0, i1, i2] = T.if_then_else((((((0 + i2)))) < (3)), v20[i0, i1, i2], (0.0))
            v22 = T.alloc_fragment((1024, 4), T.float32)
            T.annotate_layout({v21: TL.Fragment([1024, 4, 4], forward_fn=lambda p, q, r: (p % 1024, ((p // 1024) * 4 + q) * 4 + r)), v22: TL.Fragment([1024, 4], forward_fn=lambda p, q: (p % 1024, (p // 1024) * 4 + q))})
            T.reduce_sum(v21, v22, dim=2, clear=True)
            # v23 = ptr(arg0, _44)
            T.copy(v22, T.Tensor((T.ceildiv(D0_0, 4), 4), T.float32, arg0.data)[(((v11 + v12)) // 4):(((v11 + v12)) // 4) + 1024, (((v11 + v12)) % 4):(((v11 + v12)) % 4) + 4])

_compiled_launch_hecbench_master_moe_sum_vec4_topk3_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_moe_sum_vec4_topk3_f32
    if _compiled_launch_hecbench_master_moe_sum_vec4_topk3_f32 is None:
        _compiled_launch_hecbench_master_moe_sum_vec4_topk3_f32 = tilelang.compile(launch_hecbench_master_moe_sum_vec4_topk3_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_moe_sum_vec4_topk3_f32(*args)

