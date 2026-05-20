import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")

@T.prim_func
def launch_hecbench_master_pool_avgpool2d_grad_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.int32, arg5: T.int32, arg6: T.int32, arg7: T.int32, arg8: T.int32, arg9: T.int32):
    v0 = 255
    v1 = 256
    v2 = arg4 * arg5
    v3 = v2 * arg6
    v4 = v3 * arg7
    v5 = v4 + v0
    v6 = T.truncdiv(v5, v1)
    v7 = T.cast(v6, T.int32)
    with T.Kernel(v7, threads=256) as block_x:
        v8 = 3
        v9 = 0
        v10 = -256
        v11 = 256
        v12 = -1
        v13 = 256
        v14 = 255
        v15 = 1
        v16 = 1
        v17 = 11
        v18 = 0
        v19 = 4
        v20 = 0.0
        v21 = 1.0
        v22 = 10
        v23 = -1
        v24 = -10
        v25 = block_x
        v26 = T.cast(v25, T.int32)
        v27 = arg4 * arg5
        v28 = v27 * arg6
        v29 = v28 * arg7
        v30 = T.cast(v29, T.int32)
        v31 = v29 + v14
        v32 = T.truncdiv(v31, v13)
        v33 = T.cast(v32, T.int32)
        v34 = v32 * v13
        v35 = T.cast(v34, T.int32)
        v36 = 0.0
        v37 = v25 * v13
        v39 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v39[i0] = (v36)
        for v38 in T.serial(0, 1):
            v41 = v33 * v11
            v42 = v26 * v10
            v43 = v38 * v35
            v51 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v51[i0] = (T.if_then_else(((v38) < (T.truncdiv(((((((0 + i0) * (-1)) + (v41)) + (v30)) + (v42)) + (-1)), (v41)))), (0.0), v39[i0]))
            for v50 in T.serial(v9, v8, v15):
                v55 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    v55[i0] = v51[i0]
                for v54 in T.serial(v9, v8, v15):
                    # v57 = ptr(arg2, _122)
                    for i0 in T.Parallel(256):
                        v55[i0] = (T.if_then_else(((((v38) < (T.truncdiv(((((((0 + i0) * (-1)) + (v41)) + (v30)) + (v42)) + (-1)), (v41)))) & (((T.cast((T.if_then_else((((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (-10)), (4))) + (1)))), T.int32)) + (v50)) < (T.cast((T.min(((T.truncdiv(((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (1)), (4))) + (1)), (arg8))), T.int32)))) & (((T.cast((T.if_then_else((((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (-10)), (4))) + (1)))), T.int32)) + (v54)) < (T.cast((T.min(((T.truncdiv(((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (1)), (4))) + (1)), (arg9))), T.int32)))), (v55[i0] + (((1.0) * T.ieee_frcp((T.cast((((T.min((((T.cast(((T.cast((T.if_then_else((((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (-10)), (4))) + (1)))), T.int32)) + (v50)), T.int32)) * (4)) + (10)), (arg6))) - (T.max((((T.cast(((T.cast((T.if_then_else((((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (-10)), (4))) + (1)))), T.int32)) + (v50)), T.int32)) * (4)) + (-1)), (0)))) * ((T.min((((T.cast(((T.cast((T.if_then_else((((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (-10)), (4))) + (1)))), T.int32)) + (v54)), T.int32)) * (4)) + (10)), (arg7))) - (T.max((((T.cast(((T.cast((T.if_then_else((((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (-10)), (4))) + (1)))), T.int32)) + (v54)), T.int32)) * (4)) + (-1)), (0))))), T.float32)))) * (T.if_then_else(((((v38) < (T.truncdiv(((((((0 + i0) * (-1)) + (v41)) + (v30)) + (v42)) + (-1)), (v41)))) & (((T.cast((T.if_then_else((((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (-10)), (4))) + (1)))), T.int32)) + (v50)) < (T.cast((T.min(((T.truncdiv(((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (1)), (4))) + (1)), (arg8))), T.int32)))) & (((T.cast((T.if_then_else((((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (-10)), (4))) + (1)))), T.int32)) + (v54)) < (T.cast((T.min(((T.truncdiv(((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (1)), (4))) + (1)), (arg9))), T.int32)))), arg2[((T.cast((((T.cast(((T.cast((T.if_then_else((((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))) + (-10)), (4))) + (1)))), T.int32)) + (v50)), T.int32)) * (arg9)) + (T.cast(((T.cast((T.if_then_else((((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (1)) < (11)), (0), ((T.truncdiv(((T.truncmod((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))) + (-10)), (4))) + (1)))), T.int32)) + (v54)), T.int32))), T.int32)) + (T.cast((((((T.truncdiv((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))), (arg5))) * (arg8)) * (arg9)) * (arg5)) + (((T.truncmod((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v37) + (T.cast((0 + i0), T.int32))), T.int32)) + (v43)), T.int32)), (arg7))), (arg6))), (arg5))) * (arg8)) * (arg9))), T.int32)))], 0)))), v55[i0]))
                for i0 in T.Parallel(256):
                    v51[i0] = v55[i0]
            v58 = v26 * v11
            v59 = v38 * v41
            # v60 = ptr(arg3, _91)
            for i0 in T.Parallel(256):
                if ((v38) < (T.truncdiv(((((((0 + i0) * (-1)) + (v41)) + (v30)) + (v42)) + (-1)), (v41)))):
                    arg3[(((0 + i0) + (v58)) + (v59))] = v51[i0]
            for i0 in T.Parallel(256):
                v39[i0] = v51[i0]

_compiled_launch_hecbench_master_pool_avgpool2d_grad_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_pool_avgpool2d_grad_f32
    if _compiled_launch_hecbench_master_pool_avgpool2d_grad_f32 is None:
        _compiled_launch_hecbench_master_pool_avgpool2d_grad_f32 = tilelang.compile(launch_hecbench_master_pool_avgpool2d_grad_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_pool_avgpool2d_grad_f32(*args)

