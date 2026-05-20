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
def launch_hecbench_master_attention_merge_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.Tensor((D4_0,), T.float32), arg5: T.Tensor((D5_0,), T.float32), arg6: T.int32, arg7: T.int32, arg8: T.int32):
    v0 = 4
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
        v12 = 4
        v13 = 0
        v14 = 4
        v15 = float("inf")
        v16 = 0
        v17 = block_x
        v18 = T.cast(v17, T.int32)
        v19 = T.truncdiv(arg8, v12)
        v20 = arg6 * arg7
        v21 = v20 * v19
        v22 = T.cast(v21, T.int32)
        v23 = T.cast(arg7, T.int32)
        v24 = v17 * v11
        v26 = v18 * v10
        # v29 = ptr(arg4, _42)
        v30 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if (((0 + i0) + (v26)) < (v22)):
                v30[i0] = arg4[((T.cast(((T.truncdiv((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg7)), T.int32)) + (T.if_then_else(((T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))) < (0)), ((T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))) + (v23)), (T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))))))]
            else:
                v30[i0] = 0
        # v31 = ptr(arg5, _42)
        v32 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if (((0 + i0) + (v26)) < (v22)):
                v32[i0] = arg5[((T.cast(((T.truncdiv((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg7)), T.int32)) + (T.if_then_else(((T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))) < (0)), ((T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))) + (v23)), (T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))))))]
            else:
                v32[i0] = 0
        v35 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v35[i0] = T.if_then_else(((T.abs(v30[i0])) == (float("inf"))), (-float("inf")), v30[i0])
        v36 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v36[i0] = T.if_then_else(((T.abs(v32[i0])) == (float("inf"))), (-float("inf")), v32[i0])
        v37 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v37[i0] = T.max(v35[i0], v36[i0])
        v38 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v38[i0] = T.exp((v35[i0] - v37[i0]))
        v39 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v39[i0] = T.exp((v36[i0] - v37[i0]))
        v40 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v40[i0] = v38[i0] + v39[i0]
        # v42 = ptr(arg0, _78)
        # v43 = ptr(arg1, _78)
        # v44 = ptr(arg2, _78)
        for i0, i1 in T.Parallel(128, 4):
            if ((((((0 + i0) + (v26)) < (v22)) & (((T.truncmod(((v24) + (T.cast((0 + i0), T.int32))), (v19))) * (4)) < (arg8))))):
                arg0[((((((0 + i1))) + ((((T.cast((T.truncmod(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)) * (4))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg8)), T.int32)))))] = (((T.if_then_else(((((((0 + i0) + (v26)) < (v22)) & (((T.truncmod(((v24) + (T.cast((0 + i0), T.int32))), (v19))) * (4)) < (arg8))))), arg1[((((((0 + i1))) + ((((T.cast((T.truncmod(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)) * (4))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg8)), T.int32)))))], 0)) * (((v38[i0] * T.ieee_frcp(v40[i0]))))) + ((T.if_then_else(((((((0 + i0) + (v26)) < (v22)) & (((T.truncmod(((v24) + (T.cast((0 + i0), T.int32))), (v19))) * (4)) < (arg8))))), arg2[((((((0 + i1))) + ((((T.cast((T.truncmod(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)) * (4))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg8)), T.int32)))))], 0)) * (((v39[i0] * T.ieee_frcp(v40[i0]))))))
        # v45 = ptr(arg3, _42)
        for i0 in T.Parallel(128):
            if ((((0 + i0) + (v26)) < (v22)) & ((T.truncmod(((v24) + (T.cast((0 + i0), T.int32))), (v19))) == (0))):
                arg3[((T.cast(((T.truncdiv((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), (arg7))) * (arg7)), T.int32)) + (T.if_then_else(((T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))) < (0)), ((T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))) + (v23)), (T.truncmod((T.cast((T.truncdiv(((v24) + (T.cast((0 + i0), T.int32))), (v19))), T.int32)), (v23))))))] = ((T.log(v40[i0])) + v37[i0])

_compiled_launch_hecbench_master_attention_merge_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_attention_merge_f32
    if _compiled_launch_hecbench_master_attention_merge_f32 is None:
        _compiled_launch_hecbench_master_attention_merge_f32 = tilelang.compile(launch_hecbench_master_attention_merge_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_attention_merge_f32(*args)

