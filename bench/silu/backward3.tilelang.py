import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_silu_backward3(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int64):
    v0 = 255
    v1 = 256
    v2 = 4
    v3 = T.truncdiv(arg3, v2)
    v4 = v3 + v0
    v5 = T.truncdiv(v4, v1)
    v6 = T.reinterpret(T.cast(v5, T.uint32), T.int32)
    v7 = T.cast(v6, T.int32)
    with T.Kernel(v7, threads=256) as block_x:
        v8 = 4
        v9 = 255
        v10 = -256
        v11 = -4
        v12 = -1
        v13 = 256
        v14 = 4
        v15 = 256
        v16 = 4
        v17 = 1.0
        v18 = block_x
        v19 = T.cast(v18, T.int32)
        v20 = T.truncdiv(arg3, v14)
        v21 = T.cast(v20, T.int32)
        v22 = T.cast(arg3, T.int32)
        v23 = T.cast(T.cast(T.reinterpret(T.cast(v18, T.uint32), T.int32), T.uint32), T.uint64)
        v24 = v23 * v15
        v25 = v19 * v13
        # v28 = ptr(arg0, _27)
        v29 = T.alloc_fragment((256, 4), T.float32)
        for i0, i1 in T.Parallel(256, 4):
            v29[i0, i1] = ((1.0))
        # v30 = ptr(arg1, _27)
        v31 = T.alloc_fragment((256, 4), T.float32)
        for i0, i1 in T.Parallel(256, 4):
            if (((((0 + i0) + (v25)) < (v21)))):
                v31[i0, i1] = arg1[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))]
            else:
                v31[i0, i1] = 0
        v32 = T.alloc_fragment((256, 4), T.float32)
        for i0, i1 in T.Parallel(256, 4):
            v32[i0, i1] = v29[i0, i1] * T.ieee_frcp(((T.exp((-v31[i0, i1]))) + v29[i0, i1]))
        # v33 = ptr(arg2, _27)
        for i0, i1 in T.Parallel(256, 4):
            if (((((0 + i0) + (v25)) < (v21)))):
                arg2[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))] = ((T.if_then_else((((((0 + i0) + (v25)) < (v21)))), arg0[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))], 0)) * (v32[i0, i1] * ((v31[i0, i1] * (v29[i0, i1] - v32[i0, i1])) + v29[i0, i1])))
        for v34 in T.serial(0, 1):
            v36 = v21 * v11
            v37 = v19 * v10
            v40 = v21 * v8
            v41 = v34 * v13
            # v42 = ptr(arg1, _67)
            v43 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                if ((v34) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v36)) + (v37)) + (255)), (256)))):
                    v43[i0] = arg1[((((0 + i0) + (v25)) + (v40)) + (v41))]
                else:
                    v43[i0] = 0
            v44 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v44[i0] = (1.0) * T.ieee_frcp(((T.exp((-v43[i0]))) + (1.0)))
            # v45 = ptr(arg0, _67)
            # v46 = ptr(arg2, _67)
            for i0 in T.Parallel(256):
                if ((v34) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v36)) + (v37)) + (255)), (256)))):
                    arg2[((((0 + i0) + (v25)) + (v40)) + (v41))] = ((T.if_then_else(((v34) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v36)) + (v37)) + (255)), (256)))), arg0[((((0 + i0) + (v25)) + (v40)) + (v41))], 0)) * (v44[i0] * ((v43[i0] * ((1.0) - v44[i0])) + (1.0))))

_compiled_launch_hecbench_master_silu_backward3 = None
def run(*args):
    global _compiled_launch_hecbench_master_silu_backward3
    if _compiled_launch_hecbench_master_silu_backward3 is None:
        _compiled_launch_hecbench_master_silu_backward3 = tilelang.compile(launch_hecbench_master_silu_backward3, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_silu_backward3(*args)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

