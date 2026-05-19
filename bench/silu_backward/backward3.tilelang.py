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
        v9 = 256
        v10 = 255
        v11 = -256
        v12 = -4
        v13 = -1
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
        # v27 = ptr(arg0, _25)
        v28 = T.alloc_fragment((256, 4), T.float32)
        for i0, i1 in T.Parallel(256, 4):
            v28[i0, i1] = ((1.0))
        # v29 = ptr(arg1, _25)
        v30 = T.alloc_fragment((256, 4), T.float32)
        for i0, i1 in T.Parallel(256, 4):
            if (((-(0 + i0) - (v19) * 256 + (v21) - 1 >= 0))):
                v30[i0, i1] = arg1[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))]
            else:
                v30[i0, i1] = 0
        v31 = T.alloc_fragment((256, 4), T.float32)
        for i0, i1 in T.Parallel(256, 4):
            v31[i0, i1] = v28[i0, i1] / ((T.exp((-v30[i0, i1]))) + v28[i0, i1])
        # v32 = ptr(arg2, _25)
        for i0, i1 in T.Parallel(256, 4):
            if (((-(0 + i0) - (v19) * 256 + (v21) - 1 >= 0))):
                arg2[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))] = ((T.if_then_else((((-(0 + i0) - (v19) * 256 + (v21) - 1 >= 0))), arg0[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))], 0)) * (v31[i0, i1] * ((v30[i0, i1] * (v28[i0, i1] - v31[i0, i1])) + v28[i0, i1])))
        for v33 in T.serial(0, 1):
            v35 = v21 * v12
            v36 = v19 * v11
            v39 = v33 * v9
            v40 = v21 * v8
            v41 = v19 * v9
            # v42 = ptr(arg1, _68)
            v43 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                if ((v33) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v35)) + (v36)) + (255)), (256)))):
                    v43[i0] = arg1[((((v39) + (0 + i0)) + (v40)) + (v41))]
                else:
                    v43[i0] = 0
            v44 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v44[i0] = (1.0) / ((T.exp((-v43[i0]))) + (1.0))
            # v45 = ptr(arg0, _68)
            # v46 = ptr(arg2, _68)
            for i0 in T.Parallel(256):
                if ((v33) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v35)) + (v36)) + (255)), (256)))):
                    arg2[((((v39) + (0 + i0)) + (v40)) + (v41))] = ((T.if_then_else(((v33) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v35)) + (v36)) + (255)), (256)))), arg0[((((v39) + (0 + i0)) + (v40)) + (v41))], 0)) * (v44[i0] * ((v43[i0] * ((1.0) - v44[i0])) + (1.0))))

_compiled_launch_hecbench_master_silu_backward3 = None
def run(*args):
    global _compiled_launch_hecbench_master_silu_backward3
    if _compiled_launch_hecbench_master_silu_backward3 is None:
        _compiled_launch_hecbench_master_silu_backward3 = tilelang.compile(launch_hecbench_master_silu_backward3, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_silu_backward3(*args)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

