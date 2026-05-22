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
def launch_hecbench_master_reshape_kv_cache_f32_fp8(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.int8), arg3: T.Tensor((D3_0,), T.int8), arg4: T.Tensor((D4_0,), T.int64), arg5: T.int32, arg6: T.int32, arg7: T.int32, arg8: T.int32, arg9: T.int32, arg10: T.float32, arg11: T.float32):
    with T.Kernel(1024, threads=512) as block_x:
        v0 = 16384.0
        v1 = 4096
        v2 = 8
        v3 = 0
        v4 = 1139802112
        v5 = -2147483648
        v6 = 127
        v7 = 1015021568
        v8 = 20
        v9 = 1
        v10 = 24
        v11 = -1006108673
        v12 = -1182793728
        v13 = 16
        v14 = 512
        v15 = 32
        v16 = 8
        v17 = 32
        v18 = 256
        v19 = 4096
        v20 = 131072
        v21 = block_x
        v22 = T.cast(v21, T.int32)
        # v23 = ptr(arg4, v22)
        v24 = arg4[v22]
        v25 = v24 >= v3
        v26 = T.truncdiv(v24, v15)
        v27 = T.truncmod(v24, v15)
        v28 = v27 * v16
        v29 = T.cast(v28, T.int32)
        v30 = T.cast(v27, T.int32)
        v31 = v26 * v20
        v32 = T.cast(v31, T.int32)
        # v37 = ptr(arg2, _39)
        # v40 = ptr(arg0, _49)
        for i0, i1 in T.Parallel(512, 8):
            if ((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))):
                arg2[(((((((0 + i1))) + (v29)) + (((T.cast(((T.truncmod((T.cast((0 + i0), T.int32)), (16))) * (256)), T.int32))))) + (((T.cast(((T.truncdiv((T.cast((0 + i0), T.int32)), (16))) * (4096)), T.int32))))) + (v32))] = ((T.if_then_else((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) & (-2147483648))) >= (1139802112)), (127), (T.if_then_else((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) & (-2147483648))) < (1015021568)), (((((T.reinterpret(((T.reinterpret(((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) & (-2147483648))), T.float32)) + (16384.0)), T.int32)) + (-1182793728))) & (255))), ((((((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) & (-2147483648))) + (-1006108673)) + (T.cast(T.reinterpret(T.cast((((((((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) & (-2147483648))) >> (20)) & (1))) & (255)))) & (255)), T.uint8), T.int8), T.int32))) >> (20))) & (255))))))) | ((((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg0[((((((0 + i0))) * (8)) + ((v22) * (4096))) + (((0 + i1))))], 0)) * T.ieee_frcp((arg10))), T.int32)) & (-2147483648)) >> (24))) & (255))))
        # v52 = ptr(arg3, _98)
        # v53 = ptr(arg1, _101)
        for i0, i1 in T.Parallel(512, 8):
            if ((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))):
                arg3[(((((0 + i1))) * (32)) + ((((((v32) + (T.cast(((T.truncdiv((T.cast((0 + i0), T.int32)), (16))) * (4096)), T.int32))) + (T.cast(((T.truncmod((T.cast((0 + i0), T.int32)), (16))) * (256)), T.int32))) + (v30)))))] = ((T.if_then_else((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) & (-2147483648))) >= (1139802112)), (127), (T.if_then_else((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) & (-2147483648))) < (1015021568)), (((((T.reinterpret(((T.reinterpret(((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) & (-2147483648))), T.float32)) + (16384.0)), T.int32)) + (-1182793728))) & (255))), ((((((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) & (-2147483648))) + (-1006108673)) + (T.cast(T.reinterpret(T.cast((((((((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) ^ ((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) & (-2147483648))) >> (20)) & (1))) & (255)))) & (255)), T.uint8), T.int8), T.int32))) >> (20))) & (255))))))) | ((((((T.reinterpret(((T.if_then_else(((((v25) & ((T.cast((0 + i0), T.int32)) < (512))))), arg1[((((((0 + i0))) * (8)) + (((0 + i1)))) + ((v22) * (4096)))], 0)) * T.ieee_frcp((arg11))), T.int32)) & (-2147483648)) >> (24))) & (255))))

_compiled_launch_hecbench_master_reshape_kv_cache_f32_fp8 = None
def run(*args):
    global _compiled_launch_hecbench_master_reshape_kv_cache_f32_fp8
    if _compiled_launch_hecbench_master_reshape_kv_cache_f32_fp8 is None:
        _compiled_launch_hecbench_master_reshape_kv_cache_f32_fp8 = tilelang.compile(launch_hecbench_master_reshape_kv_cache_f32_fp8, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_reshape_kv_cache_f32_fp8(*args)

