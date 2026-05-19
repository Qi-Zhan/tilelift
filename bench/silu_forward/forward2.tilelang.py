import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_silu_forward2(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int64):
    v0 = 255
    v1 = 256
    v2 = 4
    v3 = T.truncdiv(arg2, v2)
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
        v20 = T.truncdiv(arg2, v14)
        v21 = T.cast(v20, T.int32)
        v22 = T.cast(arg2, T.int32)
        v23 = T.cast(T.cast(T.reinterpret(T.cast(v18, T.uint32), T.int32), T.uint32), T.uint64)
        v24 = v23 * v15
        # v27 = ptr(arg0, _25)
        v28 = T.alloc_fragment((256, 4), T.float32)
        for i0, i1 in T.Parallel(256, 4):
            if (((-(0 + i0) - (v19) * 256 + (v21) - 1 >= 0))):
                v28[i0, i1] = arg0[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))]
            else:
                v28[i0, i1] = 0
        # v29 = ptr(arg1, _25)
        for i0, i1 in T.Parallel(256, 4):
            if (((-(0 + i0) - (v19) * 256 + (v21) - 1 >= 0))):
                arg1[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))] = (v28[i0, i1] / ((T.exp((-v28[i0, i1]))) + (((1.0)))))
        for v30 in T.serial(0, 1):
            v32 = v21 * v12
            v33 = v19 * v11
            v36 = v30 * v9
            v37 = v21 * v8
            v38 = v19 * v9
            # v39 = ptr(arg0, _61)
            v40 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                if ((v30) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v32)) + (v33)) + (255)), (256)))):
                    v40[i0] = arg0[((((v36) + (0 + i0)) + (v37)) + (v38))]
                else:
                    v40[i0] = 0
            # v41 = ptr(arg1, _61)
            for i0 in T.Parallel(256):
                if ((v30) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v32)) + (v33)) + (255)), (256)))):
                    arg1[((((v36) + (0 + i0)) + (v37)) + (v38))] = (v40[i0] / ((T.exp((-v40[i0]))) + (1.0)))

_compiled_launch_hecbench_master_silu_forward2 = None
def run(*args):
    global _compiled_launch_hecbench_master_silu_forward2
    if _compiled_launch_hecbench_master_silu_forward2 is None:
        _compiled_launch_hecbench_master_silu_forward2 = tilelang.compile(launch_hecbench_master_silu_forward2, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_silu_forward2(*args)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

