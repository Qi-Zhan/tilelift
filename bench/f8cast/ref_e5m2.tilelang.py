import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_f8cast_ref_e5m2_f32_u8(arg0: T.Tensor((D0_0,), T.int8), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32):
    v0 = 256
    v1 = 255
    v2 = arg2 + v1
    v3 = T.truncdiv(v2, v0)
    v4 = T.cast(v3, T.int32)
    with T.Kernel(v4, threads=256) as block_x:
        v5 = 128.0
        v6 = 256
        v7 = -938475521
        v8 = 24
        v9 = 1
        v10 = 21
        v11 = -2147483648
        v12 = -1124073472
        v13 = 947912704
        v14 = 124
        v15 = 127
        v16 = 2139095040
        v17 = 1199570944
        v18 = block_x
        v19 = T.cast(v18, T.int32)
        v20 = T.cast(arg2, T.int32)
        v21 = v19 * v6
        # v22 = ptr(arg1, _6)
        # v35 = ptr(arg0, _6)
        for i0 in T.Parallel(256):
            if (((0 + i0) + (v21)) < (v20)):
                arg0[((0 + i0) + (v21))] = ((T.if_then_else((((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) & (-2147483648))) >= (1199570944)), (T.if_then_else((((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) & (-2147483648))) > (2139095040)), (127), (124))), (T.if_then_else((((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) & (-2147483648))) < (947912704)), (((((T.reinterpret(((T.reinterpret(((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) & (-2147483648))), T.float32)) + (128.0)), T.int32)) + (-1124073472))) & (255))), ((((((((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) & (-2147483648))) + (-938475521)) + ((((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) ^ ((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) & (-2147483648))) >> (21)) & (1))) >> (21))) & (255))))))) | ((((((T.reinterpret((T.if_then_else((((0 + i0) + (v21)) < (v20)), arg1[((0 + i0) + (v21))], 0)), T.int32)) & (-2147483648)) >> (24))) & (255))))

_compiled_launch_hecbench_master_f8cast_ref_e5m2_f32_u8 = None
def run(*args):
    global _compiled_launch_hecbench_master_f8cast_ref_e5m2_f32_u8
    if _compiled_launch_hecbench_master_f8cast_ref_e5m2_f32_u8 is None:
        _compiled_launch_hecbench_master_f8cast_ref_e5m2_f32_u8 = tilelang.compile(launch_hecbench_master_f8cast_ref_e5m2_f32_u8, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_f8cast_ref_e5m2_f32_u8(*args)

