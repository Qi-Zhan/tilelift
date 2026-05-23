import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")

@T.prim_func
def launch_hecbench_master_attention_kernel2_block_reduce_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.int32, arg5: T.int32):
    v0 = T.cast(arg5, T.int32)
    with T.Kernel(v0, threads=256) as block_x:
        v1 = 0
        v2 = 256
        v3 = 255
        v4 = -1
        v5 = 0.0
        v6 = block_x
        v7 = T.cast(v6, T.int32)
        v8 = T.cast(arg5, T.int32)
        v9 = T.cast(arg4, T.int32)
        # v11 = ptr(arg0, v1)
        v12 = arg0[v1]
        v14 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v14[i0] = (0.0)
        for v13 in T.serial(0, ((v9 + 255) // 256)):
            v18 = v13 * v2
            # v19 = ptr(arg1, _27)
            # v20 = ptr(arg2, _36)
            for i0 in T.Parallel(256):
                v14[i0] = (T.if_then_else(((v13) < (T.truncdiv(((((0 + i0) * (-1)) + (v9)) + (255)), (256)))), (v14[i0] + (((T.__exp((T.if_then_else(((v13) < (T.truncdiv(((((0 + i0) * (-1)) + (v9)) + (255)), (256)))), arg1[((0 + i0) + (v18))], 0)))) * T.ieee_frcp((v12))) * (T.if_then_else(((v13) < (T.truncdiv(((((0 + i0) * (-1)) + (v9)) + (255)), (256)))), arg2[((((0 + i0) + (v18)) * (v8)) + (v7))], 0)))), v14[i0]))
        v21 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v14: TL.Fragment([256], forward_fn=lambda q: (q % 256, q // 256)), v21: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v14, v21, dim=0, clear=True)
        # v23 = ptr(arg3, v7)
        for i0 in T.Parallel(256):
            if ((0) == (0 + i0)):
                arg3[v7] = (v21[0])

_compiled_launch_hecbench_master_attention_kernel2_block_reduce_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_attention_kernel2_block_reduce_f32
    if _compiled_launch_hecbench_master_attention_kernel2_block_reduce_f32 is None:
        _compiled_launch_hecbench_master_attention_kernel2_block_reduce_f32 = tilelang.compile(launch_hecbench_master_attention_kernel2_block_reduce_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_attention_kernel2_block_reduce_f32(*args)

