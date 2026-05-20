import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D4_0 = T.dynamic("D4_0")

@T.prim_func
def launch_hecbench_master_dense_embedding_esuhm3_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.Tensor((D4_0,), T.int32), arg5: T.int32):
    v0 = T.cast(arg5, T.int32)
    with T.Kernel(v0, threads=256) as block_x:
        v1 = 1
        v2 = 0
        v3 = 256
        v4 = block_x
        v5 = T.cast(v4, T.int32)
        v6 = T.cast(arg3, T.int32)
        # v7 = ptr(arg4, v5)
        v8 = arg4[v5]
        v9 = T.cast(v8, T.int32)
        v10 = v5 + v1
        # v11 = ptr(arg4, v10)
        v12 = arg4[v10]
        v13 = v12 - v8
        v14 = T.cast(v13, T.int32)
        for v15 in T.serial(v2, v14, v3):
            # v16 = ptr(arg0, _17)
            v17 = T.alloc_fragment((256,), T.int32)
            for i0 in T.Parallel(256):
                v17[i0] = ((v9) + ((v15) + (0 + i0)))
            v18 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                if (((v15) + (0 + i0)) < (v14)):
                    v18[i0] = arg0[v17[i0]]
                else:
                    v18[i0] = 0
            v19 = v5 * v6
            # v20 = ptr(arg1, _24)
            # v21 = ptr(arg2, _17)
            for i0 in T.Parallel(256):
                if (((v15) + (0 + i0)) < (v14)):
                    arg2[((v9) + ((v15) + (0 + i0)))] = (v18[i0] + (T.if_then_else((((v15) + (0 + i0)) < (v14)), arg1[((v19) + (T.truncmod(((v15) + (0 + i0)), (v6))))], 0)))

_compiled_launch_hecbench_master_dense_embedding_esuhm3_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_dense_embedding_esuhm3_f32
    if _compiled_launch_hecbench_master_dense_embedding_esuhm3_f32 is None:
        _compiled_launch_hecbench_master_dense_embedding_esuhm3_f32 = tilelang.compile(launch_hecbench_master_dense_embedding_esuhm3_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_dense_embedding_esuhm3_f32(*args)

