import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_convolution3d_s1_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32, arg6: T.int32, arg7: T.int32, arg8: T.int32):
    v0 = 16
    v1 = arg7 - arg8
    v2 = arg6 - arg8
    v3 = v2 + v0
    v4 = T.truncdiv(v3, v0)
    v5 = v1 + v0
    v6 = T.truncdiv(v5, v0)
    v7 = v6 * v4
    v8 = T.cast(arg3, T.int32)
    v9 = T.cast(arg5, T.int32)
    v10 = T.cast(v7, T.int32)
    with T.Kernel(v8, v9, v10, threads=128) as (block_x, block_y, block_z):
        v11 = 0.0
        v12 = 16
        v13 = 1
        v14 = block_x
        v15 = block_y
        v16 = T.cast(v15, T.int32)
        v17 = block_z
        v18 = T.cast(arg8, T.int32)
        v19 = T.cast(arg4, T.int32)
        v20 = arg7 - arg8
        v21 = v20 + v13
        v22 = arg6 - arg8
        v23 = v22 + v13
        v24 = v22 + v12
        v25 = T.truncdiv(v24, v12)
        v26 = T.cast(arg6, T.int32)
        v27 = T.cast(arg7, T.int32)
        v28 = v14 * arg4
        v29 = v28 * arg7
        v30 = v29 * arg6
        v31 = T.cast(v30, T.int32)
        v32 = v14 * arg5
        v33 = v32 * v21
        v34 = v33 * v23
        v35 = T.cast(v34, T.int32)
        v36 = v15 * v21
        v37 = v36 * v23
        v38 = T.cast(v37, T.int32)
        v39 = v17 % v25
        v40 = v39 * v12
        v41 = v17 // v25
        v42 = v41 * v12
        v43 = v35 + v38
        v46 = T.alloc_fragment((16, 16), T.float32)
        for i0, i1 in T.Parallel(16, 16):
            v46[i0, i1] = (0.0)
        for v45 in T.serial(0, v19):
            v47 = v45 * v27
            v48 = v47 * v26
            v50 = T.alloc_fragment((16, 16), T.float32)
            for i0, i1 in T.Parallel(16, 16):
                v50[i0, i1] = v46[i0, i1]
            for v49 in T.serial(0, v18):
                v52 = T.alloc_fragment((16, 16), T.float32)
                for i0, i1 in T.Parallel(16, 16):
                    v52[i0, i1] = v50[i0, i1]
                for v51 in T.serial(0, v18):
                    v53 = v51 + v31
                    # v54 = ptr(arg0, _69)
                    v55 = v16 * v19
                    v56 = v55 * v18
                    v57 = v56 * v18
                    v58 = v51 + v57
                    v59 = v49 * v18
                    v60 = v58 + v59
                    v61 = v45 * v18
                    v62 = v61 * v18
                    v63 = v60 + v62
                    # v64 = ptr(arg1, v63)
                    for i0, i1 in T.Parallel(16, 16):
                        v52[i0, i1] = (v52[i0, i1] + ((T.if_then_else(((((v42) + (T.cast((((0 + i1))), T.int32))) < (v21)) & (((v40) + (T.cast((((0 + i0))), T.int32))) < (v23))), arg0[((((v53) + (T.cast(((v40) + (T.cast((((0 + i0))), T.int32))), T.int32))) + (v48)) + (((v49) + (T.cast(((v42) + (T.cast((((0 + i1))), T.int32))), T.int32))) * (v26)))], 0)) * (T.if_then_else(((((v42) + (T.cast((((0 + i1))), T.int32))) < (v21)) & (((v40) + (T.cast((((0 + i0))), T.int32))) < (v23))), arg1[v63], 0))))
                for i0, i1 in T.Parallel(16, 16):
                    v50[i0, i1] = v52[i0, i1]
            for i0, i1 in T.Parallel(16, 16):
                v46[i0, i1] = v50[i0, i1]
        # v66 = ptr(arg2, _54)
        for i0, i1 in T.Parallel(16, 16):
            if ((((v42) + (T.cast((((0 + i1))), T.int32))) < (v21)) & (((v40) + (T.cast((((0 + i0))), T.int32))) < (v23))):
                arg2[(((v43) + (T.cast((((v42) + (T.cast((((0 + i1))), T.int32))) * (v23)), T.int32))) + (T.cast(((v40) + (T.cast((((0 + i0))), T.int32))), T.int32)))] = v46[i0, i1]

_compiled_launch_hecbench_master_convolution3d_s1_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution3d_s1_f32
    if _compiled_launch_hecbench_master_convolution3d_s1_f32 is None:
        _compiled_launch_hecbench_master_convolution3d_s1_f32 = tilelang.compile(launch_hecbench_master_convolution3d_s1_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution3d_s1_f32(*args)

