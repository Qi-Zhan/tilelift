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
        v11 = 128
        v12 = 8
        v13 = 8
        v14 = float("inf")
        v15 = 0
        v16 = block_x
        v17 = T.cast(v16, T.int32)
        v18 = T.truncdiv(arg8, v12)
        v19 = arg6 * arg7
        v20 = v19 * v18
        v21 = T.cast(v20, T.int32)
        v22 = v16 * v11
        v23 = v17 * v10
        # v26 = ptr(arg4, _35)
        v27 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if (((0 + i0) + (v23)) < (v21)):
                v27[i0] = arg4[((T.cast(((T.truncdiv((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)), T.int32)) + (T.cast((T.truncmod((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))), T.int32)))]
            else:
                v27[i0] = 0
        # v28 = ptr(arg5, _35)
        v29 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if (((0 + i0) + (v23)) < (v21)):
                v29[i0] = arg5[((T.cast(((T.truncdiv((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)), T.int32)) + (T.cast((T.truncmod((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))), T.int32)))]
            else:
                v29[i0] = 0
        v32 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v32[i0] = T.if_then_else(((T.abs(v27[i0])) == (float("inf"))), (-float("inf")), v27[i0])
        v33 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v33[i0] = T.if_then_else(((T.abs(v29[i0])) == (float("inf"))), (-float("inf")), v29[i0])
        v34 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v34[i0] = T.max(v32[i0], v33[i0])
        v35 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v35[i0] = T.exp((v32[i0] - v34[i0]))
        v36 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v36[i0] = T.exp((v33[i0] - v34[i0]))
        v37 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v37[i0] = v35[i0] + v36[i0]
        # v39 = ptr(arg0, _71)
        # v40 = ptr(arg1, _71)
        # v41 = ptr(arg2, _71)
        for i0, i1 in T.Parallel(128, 8):
            if ((((((0 + i0) + (v23)) < (v21)) & (((T.truncmod(((v22) + (T.cast((0 + i0), T.int32))), (v18))) * (8)) < (arg8))))):
                arg0[((((((0 + i1))) + ((((T.cast((T.truncmod(((v22) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)) * (8))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg8)), T.int32)))))] = (T.cast((((T.cast((T.if_then_else(((((((0 + i0) + (v23)) < (v21)) & (((T.truncmod(((v22) + (T.cast((0 + i0), T.int32))), (v18))) * (8)) < (arg8))))), arg1[((((((0 + i1))) + ((((T.cast((T.truncmod(((v22) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)) * (8))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg8)), T.int32)))))], 0)), T.float32)) * (((v35[i0] * T.ieee_frcp(v37[i0]))))) + ((T.cast((T.if_then_else(((((((0 + i0) + (v23)) < (v21)) & (((T.truncmod(((v22) + (T.cast((0 + i0), T.int32))), (v18))) * (8)) < (arg8))))), arg2[((((((0 + i1))) + ((((T.cast((T.truncmod(((v22) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)) * (8))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg8)), T.int32)))))], 0)), T.float32)) * (((v36[i0] * T.ieee_frcp(v37[i0])))))), T.bfloat16))
        # v42 = ptr(arg3, _35)
        for i0 in T.Parallel(128):
            if ((((0 + i0) + (v23)) < (v21)) & ((T.truncmod(((v22) + (T.cast((0 + i0), T.int32))), (v18))) == (0))):
                arg3[((T.cast(((T.truncdiv((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)), T.int32)) + (T.cast((T.truncmod((T.truncdiv(((v22) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))), T.int32)))] = ((T.log(v37[i0])) + v34[i0])

_compiled_launch_hecbench_master_attention_merge_bf16 = None
def run(*args):
    global _compiled_launch_hecbench_master_attention_merge_bf16
    if _compiled_launch_hecbench_master_attention_merge_bf16 is None:
        _compiled_launch_hecbench_master_attention_merge_bf16 = tilelang.compile(launch_hecbench_master_attention_merge_bf16, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_attention_merge_bf16(*args)

