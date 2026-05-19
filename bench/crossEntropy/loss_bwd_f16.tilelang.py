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
        v2 = 64
        v3 = 8732
        v4 = 707292
        v5 = 0
        v6 = 8732
        v7 = 64
        v8 = block_x
        v9 = T.cast(v8, T.int32)
        v10 = block_y
        v11 = T.cast(v10, T.int32)
        v12 = v8 * v7
        v13 = v10 * v4
        v14 = v11 * v3
        v15 = v9 * v2
        # v16 = ptr(arg3, _17)
        # v18 = ptr(arg5, _17)
        # v20 = ptr(arg1, _17)
        # v21 = ptr(arg2, _17)
        # v23 = ptr(arg4, _17)
        v24 = T.alloc_fragment((64,), T.float16)
        for i0 in T.Parallel(64):
            v24[i0] = (T.if_then_else(((T.if_then_else((-(0 + i0) - (v9) * 64 + 8731 >= 0), arg5[(((0 + i0) + (v14)) + (v15))], 0)) != (0)), (-((T.if_then_else(((-(0 + i0) - (v9) * 64 + 8731 >= 0) & ((T.if_then_else((-(0 + i0) - (v9) * 64 + 8731 >= 0), arg5[(((0 + i0) + (v14)) + (v15))], 0)) != (0))), arg1[(((0 + i0) + (v14)) + (v15))], 0)) + (T.if_then_else(((-(0 + i0) - (v9) * 64 + 8731 >= 0) & ((T.if_then_else((-(0 + i0) - (v9) * 64 + 8731 >= 0), arg5[(((0 + i0) + (v14)) + (v15))], 0)) != (0))), arg2[(((0 + i0) + (v14)) + (v15))], 0)))), (-(T.if_then_else(((-(0 + i0) - (v9) * 64 + 8731 >= 0) & (((T.if_then_else((-(0 + i0) - (v9) * 64 + 8731 >= 0), arg5[(((0 + i0) + (v14)) + (v15))], 0)) != (0)) != (True))), arg1[(((0 + i0) + (v14)) + (v15))], 0))))) * (T.if_then_else((-(0 + i0) - (v9) * 64 + 8731 >= 0), arg4[(((0 + i0) + (v14)) + (v15))], 0))
        # v25 = ptr(arg0, _46)
        v26 = T.alloc_fragment((64,), T.float16)
        for i0 in T.serial(0, 64):
            if (-(0 + i0) - (v9) * 64 + 8731 >= 0):
                v26[i0] = arg0[(T.cast((((v13) + ((T.reinterpret(T.cast((T.if_then_else((-(0 + i0) - (v9) * 64 + 8731 >= 0), arg3[(((0 + i0) + (v14)) + (v15))], 0)), T.uint32), T.int32)) * (8732))) + ((v12) + (T.cast((0 + i0), T.int32)))), T.int32))]
            else:
                v26[i0] = 0
        for v27 in T.serial(0, 81):
            v28 = T.cast(v27, T.int32)
            v29 = v27 * v3
            v30 = v11 * v0
            # v31 = ptr(arg0, _59)
            v32 = T.alloc_fragment((64,), T.float32)
            for i0 in T.Parallel(64):
                v32[i0] = (T.cast((T.cast((T.__exp((T.cast((T.if_then_else((-(0 + i0) - (v9) * 64 + 8731 >= 0), arg0[((((0 + i0) + (v29)) + (v30)) + (v15))], 0)), T.float32)))), T.float16)), T.float32)) * (T.cast((v24[i0] * v26[i0]), T.float32))
            # v33 = ptr(arg6, _59)
            for i0 in T.Parallel(64):
                if (-(0 + i0) - (v9) * 64 + 8731 >= 0):
                    arg6[((((0 + i0) + (v29)) + (v30)) + (v15))] = (T.cast((T.if_then_else(((v28) == (T.reinterpret(T.cast((T.if_then_else((-(0 + i0) - (v9) * 64 + 8731 >= 0), arg3[(((0 + i0) + (v14)) + (v15))], 0)), T.uint32), T.int32))), ((T.cast(v24[i0], T.float32)) - v32[i0]), (-v32[i0]))), T.float16))

_compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16 = None
def run(*args):
    global _compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16
    if _compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16 is None:
        _compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16 = tilelang.compile(launch_hecbench_master_cross_entropy_loss_bwd_f16, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_cross_entropy_loss_bwd_f16(*args)

