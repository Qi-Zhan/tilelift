import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_quant_vllm_static_scaled_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.int8), arg2: T.int32, arg3: T.int32, arg4: T.float32):
    v0 = T.cast(arg3, T.int32)
    with T.Kernel(v0, threads=1024) as block_x:
        v1 = 5137
        v2 = 1024
        v3 = 6160
        v4 = -1
        v5 = -128.0
        v6 = 127.0
        v7 = block_x
        v8 = T.cast(v7, T.int32)
        for v9 in T.serial(0, 6):
            v13 = v8 * v1
            v14 = v9 * v2
            # v15 = ptr(arg0, _16)
            v16 = T.alloc_fragment((1024,), T.float32)
            for i0 in T.Parallel(1024):
                v16[i0] = T.nearbyint(((T.if_then_else(((v9) < (T.truncdiv((((0 + i0) * (-1)) + (6160)), (1024)))), arg0[(((0 + i0) + (v13)) + (v14))], 0)) * T.ieee_frcp((arg4))))
            v18 = T.alloc_fragment((1024,), T.float32)
            for i0 in T.Parallel(1024):
                v18[i0] = T.if_then_else((v16[i0] < (-128.0)), (-128.0), v16[i0])
            # v20 = ptr(arg1, _16)
            for i0 in T.Parallel(1024):
                if ((v9) < (T.truncdiv((((0 + i0) * (-1)) + (6160)), (1024)))):
                    arg1[(((0 + i0) + (v13)) + (v14))] = (T.cast((T.if_then_else((v18[i0] > (127.0)), (127.0), v18[i0])), T.int8))

_compiled_launch_hecbench_master_quant_vllm_static_scaled_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_quant_vllm_static_scaled_f32
    if _compiled_launch_hecbench_master_quant_vllm_static_scaled_f32 is None:
        _compiled_launch_hecbench_master_quant_vllm_static_scaled_f32 = tilelang.compile(launch_hecbench_master_quant_vllm_static_scaled_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_quant_vllm_static_scaled_f32(*args)

