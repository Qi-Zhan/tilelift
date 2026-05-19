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
        v11 = 4
        v12 = 0
        v13 = 4
        v14 = float("inf")
        v15 = 0
        v16 = block_x
        v17 = T.cast(v16, T.int32)
        v18 = T.truncdiv(arg8, v11)
        v19 = arg6 * arg7
        v20 = v19 * v18
        v21 = T.cast(v20, T.int32)
        v22 = T.cast(arg7, T.int32)
        v23 = v16 * v10
        # v27 = ptr(arg4, _40)
        v28 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if (-(0 + i0) - (v17) * 128 + (v21) - 1 >= 0):
                v28[i0] = arg4[((T.cast(((T.truncdiv((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)), T.int32)) + (T.if_then_else(((T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))) < (0)), ((T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))) + (v22)), (T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))))))]
            else:
                v28[i0] = 0
        # v29 = ptr(arg5, _40)
        v30 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if (-(0 + i0) - (v17) * 128 + (v21) - 1 >= 0):
                v30[i0] = arg5[((T.cast(((T.truncdiv((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)), T.int32)) + (T.if_then_else(((T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))) < (0)), ((T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))) + (v22)), (T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))))))]
            else:
                v30[i0] = 0
        v33 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v33[i0] = T.if_then_else(((T.abs(v28[i0])) == (float("inf"))), (-float("inf")), v28[i0])
        v34 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v34[i0] = T.if_then_else(((T.abs(v30[i0])) == (float("inf"))), (-float("inf")), v30[i0])
        v35 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v35[i0] = T.max(v33[i0], v34[i0])
        v36 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v36[i0] = T.exp((v33[i0] - v35[i0]))
        v37 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v37[i0] = T.exp((v34[i0] - v35[i0]))
        v38 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            v38[i0] = v36[i0] + v37[i0]
        # v40 = ptr(arg0, _76)
        # v41 = ptr(arg1, _76)
        # v42 = ptr(arg2, _76)
        for i0, i1 in T.Parallel(128, 4):
            if ((((-(0 + i0) - (v17) * 128 + (v21) - 1 >= 0) & (((T.truncmod(((v23) + (T.cast((0 + i0), T.int32))), (v18))) * (4)) < (arg8))))):
                arg0[((((((0 + i1))) + ((((T.cast((T.truncmod(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)) * (4))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg8)), T.int32)))))] = (((T.if_then_else(((((-(0 + i0) - (v17) * 128 + (v21) - 1 >= 0) & (((T.truncmod(((v23) + (T.cast((0 + i0), T.int32))), (v18))) * (4)) < (arg8))))), arg1[((((((0 + i1))) + ((((T.cast((T.truncmod(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)) * (4))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg8)), T.int32)))))], 0)) * (((v36[i0] / v38[i0])))) + ((T.if_then_else(((((-(0 + i0) - (v17) * 128 + (v21) - 1 >= 0) & (((T.truncmod(((v23) + (T.cast((0 + i0), T.int32))), (v18))) * (4)) < (arg8))))), arg2[((((((0 + i1))) + ((((T.cast((T.truncmod(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)) * (4))))) + (((T.cast((((T.truncdiv((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)) * (arg8)), T.int32))))) + (((T.cast(((T.truncmod((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg8)), T.int32)))))], 0)) * (((v37[i0] / v38[i0])))))
        # v43 = ptr(arg3, _40)
        for i0 in T.Parallel(128):
            if ((-(0 + i0) - (v17) * 128 + (v21) - 1 >= 0) & ((T.truncmod(((v23) + (T.cast((0 + i0), T.int32))), (v18))) == (0))):
                arg3[((T.cast(((T.truncdiv((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), (arg7))) * (arg7)), T.int32)) + (T.if_then_else(((T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))) < (0)), ((T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))) + (v22)), (T.truncmod((T.cast((T.truncdiv(((v23) + (T.cast((0 + i0), T.int32))), (v18))), T.int32)), (v22))))))] = ((T.log(v38[i0])) + v35[i0])

_compiled_launch_hecbench_master_attention_merge_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_attention_merge_f32
    if _compiled_launch_hecbench_master_attention_merge_f32 is None:
        _compiled_launch_hecbench_master_attention_merge_f32 = tilelang.compile(launch_hecbench_master_attention_merge_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_attention_merge_f32(*args)

