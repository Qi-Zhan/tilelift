import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_softmax_online3_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32):
    v0 = T.cast(arg2, T.int32)
    with T.Kernel(v0, threads=256) as block_x:
        v1 = -float("inf")
        v2 = -1
        v3 = 255
        v4 = 256
        v5 = 1
        v6 = 0.0
        v7 = 0
        v8 = block_x
        v9 = T.cast(v8, T.int32)
        v10 = T.cast(arg3, T.int32)
        v11 = v10 < v7
        v12 = T.if_then_else(v11, v7, v10)
        v13 = v12 + v3
        v14 = T.truncdiv(v13, v4)
        v18 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v18[i0] = (0.0)
        v19 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v19[i0] = (-float("inf"))
        for v17 in T.serial(v7, v14, v5):
            v20 = v17 * v4
            v21 = v9 * v10
            # v24 = ptr(arg1, _31)
            v25 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                if (((0 + i0) + (v20)) < (v10)):
                    v25[i0] = arg1[(((0 + i0) + (v21)) + ((T.truncdiv((((0 + i0) * (-1)) + ((0 + i0) + (v20))), (256))) * (256)))]
                else:
                    v25[i0] = 0
            v26 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v26[i0] = T.if_then_else((v25[i0] > v19[i0]), v25[i0], v19[i0])
            for i0 in T.Parallel(256):
                v18[i0] = (T.if_then_else((((0 + i0) + (v20)) < (v10)), ((T.if_then_else((v25[i0] > v19[i0]), (v18[i0] * (T.exp((v19[i0] - v25[i0])))), v18[i0])) + (T.exp((v25[i0] - v26[i0])))), v18[i0]))
            for i0 in T.Parallel(256):
                v19[i0] = (T.if_then_else((((0 + i0) + (v20)) < (v10)), v26[i0], v19[i0]))
        v27 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v19: TL.Fragment([256], forward_fn=lambda q: (q % 256, q // 256)), v27: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_max(v19, v27, dim=0, clear=True)
        v28 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v28[i0] = v27[0]
        v29 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v29[i0] = v19[i0] - v28[i0]
        v30 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v30[i0] = T.exp(v29[i0])
        v31 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v31[i0] = v18[i0] * v30[i0]
        v32 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v31: TL.Fragment([256], forward_fn=lambda q: (q % 256, q // 256)), v32: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v31, v32, dim=0, clear=True)
        for v33 in T.serial(v7, v14, v5):
            v34 = v33 * v4
            v35 = v9 * v10
            # v38 = ptr(arg1, _31)
            # v39 = ptr(arg0, _31)
            for i0 in T.Parallel(256):
                if (((0 + i0) + (v34)) < (v10)):
                    arg0[(((0 + i0) + (v35)) + ((T.truncdiv((((0 + i0) * (-1)) + ((0 + i0) + (v34))), (256))) * (256)))] = ((T.exp(((T.if_then_else((((0 + i0) + (v34)) < (v10)), arg1[(((0 + i0) + (v35)) + ((T.truncdiv((((0 + i0) * (-1)) + ((0 + i0) + (v34))), (256))) * (256)))], 0)) - v28[i0]))) * T.ieee_frcp((v32[0])))

_compiled_launch_hecbench_master_softmax_online3_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_softmax_online3_f32
    if _compiled_launch_hecbench_master_softmax_online3_f32 is None:
        _compiled_launch_hecbench_master_softmax_online3_f32 = tilelang.compile(launch_hecbench_master_softmax_online3_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_softmax_online3_f32(*args)

