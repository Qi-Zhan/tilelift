import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")
D4_0 = T.dynamic("D4_0")
D5_0 = T.dynamic("D5_0")
D6_0 = T.dynamic("D6_0")

@T.prim_func
def launch_hecbench_master_cross_entropy_loss_bwd_f16(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.Tensor((D3_0,), T.int64), arg4: T.Tensor((D4_0,), T.float16), arg5: T.Tensor((D5_0,), T.int64), arg6: T.Tensor((D6_0,), T.float16)):
    with T.Kernel(137, 128, threads=64) as (block_x, block_y):
        v0 = 707292
        v1 = True
        v2 = 8732
        v3 = 8731
        v4 = 64
        v5 = 707292
        v6 = 0
        v7 = 8732
        v8 = 64
        v9 = block_x
        v10 = T.cast(v9, T.int32)
        v11 = block_y
        v12 = T.cast(v11, T.int32)
        v13 = v9 * v8
        v14 = v11 * v5
        v15 = v10 * v4
        v17 = v12 * v2
        # v18 = ptr(arg3, _17)
        v19 = T.alloc_fragment((64,), T.int64)
        for i0 in T.Parallel(64):
            if (((0 + i0) + (v15)) <= (8731)):
                v19[i0] = arg3[(((0 + i0) + (v15)) + (v17))]
            else:
                v19[i0] = 0
        # v21 = ptr(arg5, _17)
        # v23 = ptr(arg1, _17)
        # v24 = ptr(arg2, _17)
        # v26 = ptr(arg4, _17)
        v27 = T.alloc_fragment((64,), T.float16)
        for i0 in T.Parallel(64):
            v27[i0] = (T.if_then_else(((T.if_then_else((((0 + i0) + (v15)) <= (8731)), arg5[(((0 + i0) + (v15)) + (v17))], 0)) != (0)), (-((T.if_then_else(((((0 + i0) + (v15)) <= (8731)) & ((T.if_then_else((((0 + i0) + (v15)) <= (8731)), arg5[(((0 + i0) + (v15)) + (v17))], 0)) != (0))), arg1[(((0 + i0) + (v15)) + (v17))], 0)) + (T.if_then_else(((((0 + i0) + (v15)) <= (8731)) & ((T.if_then_else((((0 + i0) + (v15)) <= (8731)), arg5[(((0 + i0) + (v15)) + (v17))], 0)) != (0))), arg2[(((0 + i0) + (v15)) + (v17))], 0)))), (-(T.if_then_else(((((0 + i0) + (v15)) <= (8731)) & (((T.if_then_else((((0 + i0) + (v15)) <= (8731)), arg5[(((0 + i0) + (v15)) + (v17))], 0)) != (0)) != (True))), arg1[(((0 + i0) + (v15)) + (v17))], 0))))) * (T.if_then_else((((0 + i0) + (v15)) <= (8731)), arg4[(((0 + i0) + (v15)) + (v17))], 0))
        # v28 = ptr(arg0, _46)
        v29 = T.alloc_fragment((64,), T.int32)
        for i0 in T.Parallel(64):
            v29[i0] = (T.cast((((v14) + ((T.reinterpret(T.cast(v19[i0], T.uint32), T.int32)) * (8732))) + ((v13) + (T.cast((0 + i0), T.int32)))), T.int32))
        v30 = T.alloc_fragment((64,), T.float16)
        for i0 in T.Parallel(64):
            if (((0 + i0) + (v15)) <= (8731)):
                v30[i0] = arg0[v29[i0]]
            else:
                v30[i0] = 0
        for v31 in T.serial(0, 81):
            v32 = T.cast(v31, T.int32)
            v33 = v12 * v0
            v34 = v31 * v2
            # v35 = ptr(arg0, _58)
            v36 = T.alloc_fragment((64,), T.float32)
            for i0 in T.Parallel(64):
                v36[i0] = (T.cast((T.cast((T.__exp((T.cast((T.if_then_else((((0 + i0) + (v15)) <= (8731)), arg0[((((0 + i0) + (v15)) + (v33)) + (v34))], 0)), T.float32)))), T.float16)), T.float32)) * (T.cast((v27[i0] * v30[i0]), T.float32))
            # v37 = ptr(arg6, _58)
            for i0 in T.Parallel(64):
                if (((0 + i0) + (v15)) <= (8731)):
                    arg6[((((0 + i0) + (v15)) + (v33)) + (v34))] = (T.cast((T.if_then_else(((v32) == (T.reinterpret(T.cast(v19[i0], T.uint32), T.int32))), ((T.cast(v27[i0], T.float32)) - v36[i0]), (-v36[i0]))), T.float16))

_compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16 = None
def run(*args):
    global _compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16
    if _compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16 is None:
        _compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16 = tilelang.compile(launch_hecbench_master_cross_entropy_loss_bwd_f16, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16(*args)

