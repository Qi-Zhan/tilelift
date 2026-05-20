import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_quant_vllm_static_scaled_azp_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.int8), arg2: T.int32, arg3: T.int32, arg4: T.float32, arg5: T.int32):
    v0 = T.cast(arg3, T.int32)
    with T.Kernel(v0, threads=1024) as block_x:
        v1 = 5137
        v2 = 1024
        v3 = 6160
        v4 = -1
        v5 = -2147483648
        v6 = 2147483647
        v7 = 2.14748365E+9
        v8 = -2.14748365E+9
        v9 = -128
        v10 = 127
        v11 = block_x
        v12 = T.cast(v11, T.int32)
        for v13 in T.serial(0, 6):
            v17 = v12 * v1
            v18 = v13 * v2
            # v19 = ptr(arg0, _16)
            v20 = T.alloc_fragment((1024,), T.float32)
            for i0 in T.Parallel(1024):
                v20[i0] = T.nearbyint(((T.if_then_else(((v13) < (T.truncdiv((((0 + i0) * (-1)) + (6160)), (1024)))), arg0[(((0 + i0) + (v17)) + (v18))], 0)) * T.ieee_frcp((arg4))))
            # v27 = ptr(arg1, _16)
            for i0 in T.Parallel(1024):
                if ((v13) < (T.truncdiv((((0 + i0) * (-1)) + (6160)), (1024)))):
                    arg1[(((0 + i0) + (v17)) + (v18))] = ((((T.if_then_else(((T.if_then_else((((T.if_then_else((v20[i0] >= (2.14748365E+9)), (2147483647), (T.if_then_else((v20[i0] <= (-2.14748365E+9)), (-2147483648), (T.cast(v20[i0], T.int32)))))) + (arg5)) < (-128)), (-128), ((T.if_then_else((v20[i0] >= (2.14748365E+9)), (2147483647), (T.if_then_else((v20[i0] <= (-2.14748365E+9)), (-2147483648), (T.cast(v20[i0], T.int32)))))) + (arg5)))) > (127)), (127), (T.if_then_else((((T.if_then_else((v20[i0] >= (2.14748365E+9)), (2147483647), (T.if_then_else((v20[i0] <= (-2.14748365E+9)), (-2147483648), (T.cast(v20[i0], T.int32)))))) + (arg5)) < (-128)), (-128), ((T.if_then_else((v20[i0] >= (2.14748365E+9)), (2147483647), (T.if_then_else((v20[i0] <= (-2.14748365E+9)), (-2147483648), (T.cast(v20[i0], T.int32)))))) + (arg5))))))) & (255)))

_compiled_launch_hecbench_master_quant_vllm_static_scaled_azp_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_quant_vllm_static_scaled_azp_f32
    if _compiled_launch_hecbench_master_quant_vllm_static_scaled_azp_f32 is None:
        _compiled_launch_hecbench_master_quant_vllm_static_scaled_azp_f32 = tilelang.compile(launch_hecbench_master_quant_vllm_static_scaled_azp_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_quant_vllm_static_scaled_azp_f32(*args)

