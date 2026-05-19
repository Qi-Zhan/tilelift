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

@T.prim_func
def launch_hecbench_master_attention_merge_bf16(arg0: T.Tensor((D0_0,), T.bfloat16), arg1: T.Tensor((D1_0,), T.bfloat16), arg2: T.Tensor((D2_0,), T.bfloat16), arg3: T.Tensor((D3_0,), T.float32), arg4: T.Tensor((D4_0,), T.float32), arg5: T.Tensor((D5_0,), T.float32), arg6: T.int32, arg7: T.int32, arg8: T.int32):
    v0 = 8
    v1 = 127
    v2 = 128
    v3 = T.truncdiv(arg8, v0)
    v4 = arg6 * arg7
    v5 = v4 * v3
    v6 = v5 + v1
    v7 = T.truncdiv(v6, v2)
    v8 = T.cast(v7, T.int32)
    with T.Kernel(v8, threads=128) as block_x:
        v9 = -float("inf")
        v10 = 128
        v11 = 8
        v12 = 8
        v13 = float("inf")
        v14 = 0
        v15 = block_x
        v16 = T.cast(v15, T.int32)
        v17 = T.truncdiv(arg8, v11)
        v18 = arg6 * arg7
        v19 = v18 * v17
        v20 = T.cast(v19, T.int32)
        v21 = v15 * v10
        # v24 = ptr(arg4, _33)
        v25 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if (-(0 + i0) - (v16) * 128 + (v20) - 1 >= 0):
                v25[i0] = arg4[((T.cast(((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg7)), T.int32)) + (T.cast((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))), T.int32)))]
            else:
                v25[i0] = 0
        # v26 = ptr(arg5, _33)
        v27 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if (-(0 + i0) - (v16) * 128 + (v20) - 1 >= 0):
                v27[i0] = arg5[((T.cast(((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg7)), T.int32)) + (T.cast((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))), T.int32)))]
            else:
                v27[i0] = 0
        v30 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v30[i0] = T.if_then_else(((T.abs(v25[i0])) == (float("inf"))), (-float("inf")), v25[i0])
        v31 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v31[i0] = T.if_then_else(((T.abs(v27[i0])) == (float("inf"))), (-float("inf")), v27[i0])
        v32 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v32[i0] = T.max(v30[i0], v31[i0])
        v33 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v33[i0] = T.exp((v30[i0] - v32[i0]))
        v34 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v34[i0] = T.exp((v31[i0] - v32[i0]))
        v35 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v35[i0] = v33[i0] + v34[i0]
        # v37 = ptr(arg0, _69)
        # v38 = ptr(arg1, _69)
        # v39 = ptr(arg2, _69)
        for i0, i1 in T.Parallel(128, 8):
            if ((((-(0 + i0) - (v16) * 128 + (v20) - 1 >= 0) & (((T.truncmod(((v21) + (T.cast((0 + i0), T.int32))), (v17))) * (8)) < (arg8))))):
                arg0[((((((0 + i1))) + ((((T.cast((T.truncmod(((v21) + (T.cast((0 + i0), T.int32))), (v17))), T.int32)) * (8))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg8)), T.int32)))))] = (T.cast((((T.cast((T.if_then_else(((((-(0 + i0) - (v16) * 128 + (v20) - 1 >= 0) & (((T.truncmod(((v21) + (T.cast((0 + i0), T.int32))), (v17))) * (8)) < (arg8))))), arg1[((((((0 + i1))) + ((((T.cast((T.truncmod(((v21) + (T.cast((0 + i0), T.int32))), (v17))), T.int32)) * (8))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg8)), T.int32)))))], 0)), T.float32)) * (((v33[i0] / v35[i0])))) + ((T.cast((T.if_then_else(((((-(0 + i0) - (v16) * 128 + (v20) - 1 >= 0) & (((T.truncmod(((v21) + (T.cast((0 + i0), T.int32))), (v17))) * (8)) < (arg8))))), arg2[((((((0 + i1))) + ((((T.cast((T.truncmod(((v21) + (T.cast((0 + i0), T.int32))), (v17))), T.int32)) * (8))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg8)), T.int32)))))], 0)), T.float32)) * (((v34[i0] / v35[i0]))))), T.bfloat16))
        # v40 = ptr(arg3, _33)
        for i0 in T.Parallel(128):
            if ((-(0 + i0) - (v16) * 128 + (v20) - 1 >= 0) & ((T.truncmod(((v21) + (T.cast((0 + i0), T.int32))), (v17))) == (0))):
                arg3[((T.cast(((T.truncdiv((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))) * (arg7)), T.int32)) + (T.cast((T.truncmod((T.truncdiv(((v21) + (T.cast((0 + i0), T.int32))), (v17))), (arg7))), T.int32)))] = ((T.log(v35[i0])) + v32[i0])

_compiled_launch_hecbench_master_attention_merge_bf16 = None
def run(*args):
    global _compiled_launch_hecbench_master_attention_merge_bf16
    if _compiled_launch_hecbench_master_attention_merge_bf16 is None:
        _compiled_launch_hecbench_master_attention_merge_bf16 = tilelang.compile(launch_hecbench_master_attention_merge_bf16, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_attention_merge_bf16(*args)

