import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_f8cast_ref_e4m3_f32_u8(arg0: T.Tensor((D0_0,), T.int8), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32):
    v0 = 256
    v1 = 255
    v2 = arg2 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 16384.0
        v6 = 256
        v7 = -1182793728
        v8 = -1006108673
        v9 = 24
        v10 = 1
        v11 = 20
        v12 = 1015021568
        v13 = 127
        v14 = -2147483648
        v15 = 1139802112
        v16 = block_x
        v17 = T.cast(v16, T.int32)
        v18 = T.cast(arg2, T.int32)
        v19 = v17 * v6
        # v20 = ptr(arg1, _9)
        # v31 = ptr(arg0, _9)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0):
                arg0[((0 + i0) + (v19))] = ((T.if_then_else((((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) & (-2147483648))) >= (1139802112)), (127), (T.if_then_else((((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) & (-2147483648))) < (1015021568)), (((((T.reinterpret(((T.reinterpret(((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) & (-2147483648))), T.float32)) + (16384.0)), T.int32)) + (-1182793728))) & (255))), ((((((((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) & (-2147483648))) + (-1006108673)) + (T.cast(T.reinterpret(T.cast((((((((((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) & (-2147483648))) >> (20)) & (1))) & (255)))) & (255)), T.uint8), T.int8), T.int32))) >> (20))) & (255))))))) | ((((((T.reinterpret((T.if_then_else((-(0 + i0) - (v17) * 256 + (v18) - 1 >= 0), arg1[((0 + i0) + (v19))], 0)), T.int32)) & (-2147483648)) >> (24))) & (255))))

_compiled_launch_hecbench_master_f8cast_ref_e4m3_f32_u8 = None
def run(*args):
    global _compiled_launch_hecbench_master_f8cast_ref_e4m3_f32_u8
    if _compiled_launch_hecbench_master_f8cast_ref_e4m3_f32_u8 is None:
        _compiled_launch_hecbench_master_f8cast_ref_e4m3_f32_u8 = tilelang.compile(launch_hecbench_master_f8cast_ref_e4m3_f32_u8, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_f8cast_ref_e4m3_f32_u8(*args)

