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
        v14 = 0
        v15 = 2
        v16 = 2
        v17 = 0.0
        v18 = block_x
        v19 = T.cast(v18, T.int32)
        v20 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg2, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v21 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg3, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v22 = v20 * v21
        v23 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg4, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v24 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(arg5, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v25 = T.cast(arg5, T.int32)
        v26 = v23 * v16
        v27 = v24 * v16
        v28 = v26 * v27
        v29 = v23 * v24
        v30 = v21 * v29
        v31 = v22 * v29
        v32 = T.cast(v31, T.int32)
        v33 = v25 * v15
        v34 = T.cast(T.cast(T.reinterpret(T.cast(v18, T.uint32), T.int32), T.uint32), T.uint64)
        v35 = v34 * v13
        v41 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v41[i0] = (0.0)
        for v40 in T.serial(0, 2):
            v42 = v40 * v33
            v44 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v44[i0] = v41[i0]
            for v43 in T.serial(0, 2):
                # v45 = ptr(arg1, _78)
                for i0 in T.Parallel(256):
                    v44[i0] = (v44[i0] + (T.if_then_else((-(0 + i0) - (v19) * 256 + (v32) - 1 >= 0), arg1[((((((v43) + (T.cast((((T.truncdiv(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v30))) * (v21)) * (v28)), T.int32))) + (T.cast(((T.truncmod((T.truncdiv(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v29))), (v21))) * (v28)), T.int32))) + (T.cast((((T.truncmod((T.truncdiv(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v24))), (v23))) * (2)) * (v27)), T.int32))) + ((T.cast((T.truncmod(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v24))), T.int32)) * (2))) + (v42))], 0)))
            for i0 in T.Parallel(256):
                v41[i0] = v44[i0]
        # v46 = ptr(arg0, _68)
        for i0 in T.Parallel(256):
            if (-(0 + i0) - (v19) * 256 + (v32) - 1 >= 0):
                arg0[((((T.cast((((T.truncdiv(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v30))) * (v21)) * (v29)), T.int32)) + (T.cast(((T.truncmod((T.truncdiv(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v29))), (v21))) * (v29)), T.int32))) + (T.cast(((T.truncmod((T.truncdiv(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), (v24))), (v23))) * (v24)), T.int32))) + (T.if_then_else(((T.truncmod((T.cast(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), (v25))) < (0)), ((T.truncmod((T.cast(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), (v25))) + (v25)), (T.truncmod((T.cast(((v35) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), (v25))))))] = v41[i0]

_compiled_launch_hecbench_master_upsample_backward1 = None
def run(*args):
    global _compiled_launch_hecbench_master_upsample_backward1
    if _compiled_launch_hecbench_master_upsample_backward1 is None:
        _compiled_launch_hecbench_master_upsample_backward1 = tilelang.compile(launch_hecbench_master_upsample_backward1, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_upsample_backward1(*args)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

