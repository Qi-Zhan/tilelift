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
        v20 = T.truncdiv(arg2, v14)
        v21 = T.cast(v20, T.int32)
        v22 = T.cast(arg2, T.int32)
        v23 = T.cast(T.cast(T.reinterpret(T.cast(v18, T.uint32), T.int32), T.uint32), T.uint64)
        v24 = v23 * v15
        v25 = v19 * v13
        # v28 = ptr(arg0, _27)
        v29 = T.alloc_fragment((256, 4), T.float32)
        for i0, i1 in T.Parallel(256, 4):
            if (((((0 + i0) + (v25)) < (v21)))):
                v29[i0, i1] = arg0[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))]
            else:
                v29[i0, i1] = 0
        # v30 = ptr(arg1, _27)
        for i0, i1 in T.Parallel(256, 4):
            if (((((0 + i0) + (v25)) < (v21)))):
                arg1[(((((T.cast((T.cast(((v24) + (T.cast(T.cast(T.reinterpret(T.cast((T.cast((0 + i0), T.int32)), T.uint32), T.int32), T.uint32), T.uint64))), T.int32)), T.int32)) * (4)))) + (((0 + i1))))] = (v29[i0, i1] * T.ieee_frcp(((T.exp((-v29[i0, i1]))) + (((1.0))))))
        for v31 in T.serial(0, 1):
            v33 = v21 * v11
            v34 = v19 * v10
            v37 = v31 * v13
            v38 = v21 * v8
            # v39 = ptr(arg0, _61)
            v40 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                if ((v31) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v33)) + (v34)) + (255)), (256)))):
                    v40[i0] = arg0[((((0 + i0) + (v37)) + (v25)) + (v38))]
                else:
                    v40[i0] = 0
            # v41 = ptr(arg1, _61)
            for i0 in T.Parallel(256):
                if ((v31) < (T.truncdiv(((((((0 + i0) * (-1)) + (v22)) + (v33)) + (v34)) + (255)), (256)))):
                    arg1[((((0 + i0) + (v37)) + (v25)) + (v38))] = (v40[i0] * T.ieee_frcp(((T.exp((-v40[i0]))) + (1.0))))

_compiled_launch_hecbench_master_silu_forward2 = None
def run(*args):
    global _compiled_launch_hecbench_master_silu_forward2
    if _compiled_launch_hecbench_master_silu_forward2 is None:
        _compiled_launch_hecbench_master_silu_forward2 = tilelang.compile(launch_hecbench_master_silu_forward2, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_silu_forward2(*args)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

