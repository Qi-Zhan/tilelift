import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_upsample_backward1(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 255
    v1 = 256
    v2 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg2, T.uint32), T.int32), T.uint32), T.int32), T.int64)
    v3 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg3, T.uint32), T.int32), T.uint32), T.int32), T.int64)
    v4 = v2 * v3
    v5 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg4, T.uint32), T.int32), T.uint32), T.int32), T.int64)
    v6 = v4 * v5
    v7 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg5, T.uint32), T.int32), T.uint32), T.int32), T.int64)
    v8 = v6 * v7
    v9 = v8 + v0
    v10 = T.truncdiv(v9, v1)
    v11 = T.reinterpret(T.cast(v10, T.uint32), T.int32)
    v12 = T.cast(v11, T.int32)
    with T.Kernel(v12, threads=256) as block_x:
        v13 = 256
        v14 = 256
        v15 = 0
        v16 = 2
        v17 = 2
        v18 = 0.0
        v19 = block_x
        v20 = T.cast(v19, T.int32)
        v21 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg2, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v22 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg3, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v23 = v21 * v22
        v24 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg4, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v25 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg5, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v26 = T.cast(arg5, T.int32)
        v27 = v24 * v17
        v28 = v25 * v17
        v29 = v27 * v28
        v30 = v24 * v25
        v31 = v22 * v30
        v32 = v23 * v30
        v33 = T.cast(v32, T.int32)
        v34 = v26 * v16
        v35 = T.cast(T.cast(T.reinterpret(T.cast(v19, T.uint32), T.int32), T.uint32), T.uint64)
        v36 = v35 * v14
        v39 = v20 * v13
        v43 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v43[i0] = (0.0)
        for v42 in T.serial(0, 2):
            v44 = v42 * v34
            v46 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v46[i0] = v43[i0]
            for v45 in T.serial(0, 2):
                # v47 = ptr(arg1, _81)
                for i0 in T.Parallel(256):
                    v46[i0] = (T.if_then_else((((0 + i0) + (v39)) < (v33)), (v46[i0] + (T.if_then_else((((0 + i0) + (v39)) < (v33)), arg1[((((((v45) + (T.cast((((T.truncdiv(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v31))) * (v22)) * (v29)), T.int32))) + (T.cast(((T.truncmod((T.truncdiv(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v30))), (v22))) * (v29)), T.int32))) + (T.cast((((T.truncmod((T.truncdiv(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v25))), (v24))) * (2)) * (v28)), T.int32))) + ((T.cast((T.truncmod(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v25))), T.int32)) * (2))) + (v44))], 0))), v46[i0]))
            for i0 in T.Parallel(256):
                v43[i0] = (T.if_then_else((((0 + i0) + (v39)) < (v33)), v46[i0], v43[i0]))
        # v48 = ptr(arg0, _70)
        for i0 in T.Parallel(256):
            if (((0 + i0) + (v39)) < (v33)):
                arg0[((((T.cast((((T.truncdiv(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v31))) * (v22)) * (v30)), T.int32)) + (T.cast(((T.truncmod((T.truncdiv(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v30))), (v22))) * (v30)), T.int32))) + (T.cast(((T.truncmod((T.truncdiv(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v25))), (v24))) * (v25)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), (v26))) < (0)), ((T.truncmod((T.cast(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), (v26))) + (v26)), (T.truncmod((T.cast(((v36) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), (v26))))))] = v43[i0]

_compiled_launch_hecbench_master_upsample_backward1 = None
def run(*args):
    global _compiled_launch_hecbench_master_upsample_backward1
    if _compiled_launch_hecbench_master_upsample_backward1 is None:
        _compiled_launch_hecbench_master_upsample_backward1 = tilelang.compile(launch_hecbench_master_upsample_backward1, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_upsample_backward1(*args)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

