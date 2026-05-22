import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")
D4_0 = T.dynamic("D4_0")

@T.prim_func
def launch_hecbench_master_add_bias_residual_layernorm_v1_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.Tensor((D4_0,), T.float32), arg5: T.int32, arg6: T.int32):
    v0 = T.cast(arg5, T.int32)
    with T.Kernel(v0, threads=128) as block_x:
        v1 = 1.0
        v2 = 256
        v3 = 9.99999997E-7
        v4 = 1
        v5 = 0
        v6 = 0.0
        v7 = block_x
        v8 = arg6 < v2
        v9 = T.if_then_else(v8, arg6, v2)
        v10 = T.cast(v9, T.int32)
        v11 = T.cast(arg6, T.float32)
        v12 = v7 * arg6
        # v16 = ptr(arg0, _20)
        v17 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (((0 + i0) < (v10)) & (((T.cast((0 + i0), T.int32)) < (arg6)) & ((0) < (1)))):
                v17[i0] = arg0[(T.cast(((v12) + (T.cast((0 + i0), T.int32))), T.int32))]
            else:
                v17[i0] = 0
        # v18 = ptr(arg1, _20)
        v19 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (((0 + i0) < (v10)) & (((T.cast((0 + i0), T.int32)) < (arg6)) & ((0) < (1)))):
                v19[i0] = arg1[(T.cast(((v12) + (T.cast((0 + i0), T.int32))), T.int32))]
            else:
                v19[i0] = 0
        # v20 = ptr(arg2, _6)
        v21 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            if (((0 + i0) < (v10)) & (((T.cast((0 + i0), T.int32)) < (arg6)) & ((0) < (1)))):
                v21[i0] = arg2[(0 + i0)]
            else:
                v21[i0] = 0
        v22 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v22[i0] = v17[i0] + v19[i0]
        v23 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v23[i0] = v22[i0] + v21[i0]
        v24 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v24[i0] = (0.0) + v23[i0]
        v25 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v25[i0] = T.if_then_else((((T.cast((0 + i0), T.int32)) < (arg6)) & ((0) < (1))), v24[i0], (0.0))
        v26 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v25: TL.Fragment([256], forward_fn=lambda q: (q % 128, q // 128)), v26: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=128)})
        T.reduce_sum(v25, v26, dim=0, clear=True)
        v27 = v26[0] * T.ieee_frcp(v11)
        v28 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v28[i0] = v27
        v29 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v29[i0] = v23[i0] - v28[i0]
        v30 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v30[i0] = v29[i0] * v29[i0]
        v31 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v31[i0] = (0.0) + v30[i0]
        v32 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v32[i0] = T.if_then_else((((T.cast((0 + i0), T.int32)) < (arg6)) & ((0) < (1))), v31[i0], (0.0))
        v33 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v32: TL.Fragment([256], forward_fn=lambda q: (q % 128, q // 128)), v33: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=128)})
        T.reduce_sum(v32, v33, dim=0, clear=True)
        v34 = v33[0] * T.ieee_frcp(v11)
        v35 = v34 + v3
        # v37 = ptr(arg3, _6)
        # v38 = ptr(arg4, _6)
        for i0 in T.Parallel(256):
            if (((0 + i0) < (v10)) & (((T.cast((0 + i0), T.int32)) < (arg6)) & ((0) < (1)))):
                arg0[(T.cast(((v12) + (T.cast((0 + i0), T.int32))), T.int32))] = (((v29[i0] * ((1.0) * T.ieee_frcp((T.sqrt((v35)))))) * (T.if_then_else((((0 + i0) < (v10)) & (((T.cast((0 + i0), T.int32)) < (arg6)) & ((0) < (1)))), arg3[(0 + i0)], 0))) + (T.if_then_else((((0 + i0) < (v10)) & (((T.cast((0 + i0), T.int32)) < (arg6)) & ((0) < (1)))), arg4[(0 + i0)], 0)))

_compiled_launch_hecbench_master_add_bias_residual_layernorm_v1_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_add_bias_residual_layernorm_v1_f32
    if _compiled_launch_hecbench_master_add_bias_residual_layernorm_v1_f32 is None:
        _compiled_launch_hecbench_master_add_bias_residual_layernorm_v1_f32 = tilelang.compile(launch_hecbench_master_add_bias_residual_layernorm_v1_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_add_bias_residual_layernorm_v1_f32(*args)

