import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_permute_qkv_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 255
    v1 = 256
    v2 = arg2 * arg3
    v3 = v2 * arg4
    v4 = v3 + v0
    v5 = T.truncdiv(v4, v1)
    v6 = T.cast(v5, T.int32)
    with T.Kernel(v6, threads=256) as block_x:
        v7 = 256
        v8 = 256
        v9 = 2
        v10 = 0
        v11 = 2
        v12 = 3
        v13 = block_x
        v14 = T.cast(v13, T.int32)
        v15 = T.truncdiv(arg4, arg5)
        v16 = arg2 * arg3
        v17 = v16 * arg4
        v18 = T.cast(v17, T.int32)
        v19 = arg2 * v9
        v20 = v19 * arg3
        v21 = v20 * arg4
        v22 = T.cast(v21, T.int32)
        v23 = T.cast(v15, T.int32)
        v24 = arg3 * v15
        v25 = T.cast(v24, T.int32)
        v26 = arg5 * v15
        v27 = T.cast(v26, T.int32)
        v28 = v26 * arg3
        v29 = arg2 * v26
        v30 = v29 * arg3
        v31 = T.cast(v30, T.int32)
        v32 = v27 * v11
        v33 = v13 * v8
        # v36 = ptr(arg1, _67)
        v37 = v14 * v7
        # v38 = ptr(arg0, _72)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v14) * 256 + (v31) - 1 >= 0):
                arg0[((0 + i0) + (v37))] = (T.if_then_else((-(0 + i0) - (v14) * 256 + (v31) - 1 >= 0), arg1[((((T.cast(((((T.truncdiv(((v33) + (T.cast((0 + i0), T.int32))), (v28))) * (arg3)) * (3)) * (v26)), T.int32)) + (T.cast((((T.truncdiv((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), (v15))) * (3)) * (v26)), T.int32))) + (T.cast(((T.truncdiv((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))) * (v15)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), T.int32)), (v23))) < (0)), ((T.truncmod((T.cast((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), T.int32)), (v23))) + (v23)), (T.truncmod((T.cast((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), T.int32)), (v23))))))], 0))
        # v39 = ptr(arg1, _75)
        # v40 = ptr(arg0, _80)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v14) * 256 + (v31) - 1 >= 0):
                arg0[(((0 + i0) + (v18)) + (v37))] = (T.if_then_else((-(0 + i0) - (v14) * 256 + (v31) - 1 >= 0), arg1[(((((T.cast(((((T.truncdiv(((v33) + (T.cast((0 + i0), T.int32))), (v28))) * (arg3)) * (3)) * (v26)), T.int32)) + (T.cast((((T.truncdiv((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), (v15))) * (3)) * (v26)), T.int32))) + (T.cast(((T.truncdiv((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))) * (v15)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), T.int32)), (v23))) < (0)), ((T.truncmod((T.cast((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), T.int32)), (v23))) + (v23)), (T.truncmod((T.cast((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), T.int32)), (v23)))))) + (v27))], 0))
        # v41 = ptr(arg1, _84)
        # v42 = ptr(arg0, _89)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v14) * 256 + (v31) - 1 >= 0):
                arg0[(((0 + i0) + (v22)) + (v37))] = (T.if_then_else((-(0 + i0) - (v14) * 256 + (v31) - 1 >= 0), arg1[(((((T.cast(((((T.truncdiv(((v33) + (T.cast((0 + i0), T.int32))), (v28))) * (arg3)) * (3)) * (v26)), T.int32)) + (T.cast((((T.truncdiv((T.truncmod((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))), (v15))) * (3)) * (v26)), T.int32))) + (T.cast(((T.truncdiv((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), (v24))) * (v15)), T.int32))) + (v32)) + (T.if_then_else(((T.truncmod((T.if_then_else(((T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))) < (0)), ((T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))) + (v25)), (T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))))), (v23))) < (0)), ((T.truncmod((T.if_then_else(((T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))) < (0)), ((T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))) + (v25)), (T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))))), (v23))) + (v23)), (T.truncmod((T.if_then_else(((T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))) < (0)), ((T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))) + (v25)), (T.truncmod((T.cast((T.truncmod(((v33) + (T.cast((0 + i0), T.int32))), (v28))), T.int32)), (v25))))), (v23))))))], 0))

_compiled_launch_hecbench_master_permute_qkv_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_permute_qkv_f32
    if _compiled_launch_hecbench_master_permute_qkv_f32 is None:
        _compiled_launch_hecbench_master_permute_qkv_f32 = tilelang.compile(launch_hecbench_master_permute_qkv_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_permute_qkv_f32(*args)

