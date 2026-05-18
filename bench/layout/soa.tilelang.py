import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_layout_soa_i32(arg0: T.Tensor((D0_0,), T.int32), arg1: T.Tensor((D1_0,), T.int32), arg2: T.int32, arg3: T.int32, arg4: T.int32):
    v0 = 64
    v1 = arg2 // v0
    v2 = T.cast(v1, T.int32)
    with T.Kernel(v2, threads=128) as block_x:
        v3 = 64
        v4 = 0
        v5 = block_x
        v6 = T.cast(v5, T.int32)
        v7 = v6 * v3
        v10 = T.alloc_fragment((64,), T.int32)
        for i0 in T.Parallel(64):
            v10[i0] = (0)
        for v9 in T.serial(0, 4096, 256):
            v11 = T.cast(arg2, T.int32)
            # v12 = ptr(arg0, _19)
            v13 = T.alloc_fragment((256, 64), T.int32)
            T.copy(T.Tensor((T.ceildiv(D0_0, v11), v11), T.int32, arg0.data)[((((v9 * v11) + v7)) // v11):((((v9 * v11) + v7)) // v11) + 256, ((((v9 * v11) + v7)) % v11):((((v9 * v11) + v7)) % v11) + 64], v13)
            v14 = T.alloc_fragment((64,), T.int32)
            T.annotate_layout({v13: TL.Fragment([256, 64], forward_fn=lambda p, q: (q * 4 + p % 4, p // 4)), v14: TL.Fragment([64], forward_fn=lambda q, rep: (q * 4 + rep, 0), replicate=4)})
            T.reduce_sum(v13, v14, dim=0, clear=True)
            for i0 in T.Parallel(64):
                v10[i0] = (v10[i0] + v14[i0])
        # v15 = ptr(arg1, _5)
        T.copy(v10, arg1[v7:v7 + 64])

_compiled_launch_hecbench_master_layout_soa_i32 = None
def run(*args):
    global _compiled_launch_hecbench_master_layout_soa_i32
    if _compiled_launch_hecbench_master_layout_soa_i32 is None:
        _compiled_launch_hecbench_master_layout_soa_i32 = tilelang.compile(launch_hecbench_master_layout_soa_i32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_layout_soa_i32(*args)

