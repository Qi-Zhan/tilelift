import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_convolution3d_s3_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32, arg6: T.int32, arg7: T.int32, arg8: T.int32):
    v0 = 16
    v1 = arg7 - arg8
    v2 = arg6 - arg8
    v3 = v2 + v0
    v4 = T.truncdiv(v3, v0)
    v5 = v1 + v0
    v6 = T.truncdiv(v5, v0)
    v7 = v6 * v4
    v8 = T.cast(v7, T.int32)
    v9 = T.cast(arg3, T.int32)
    v10 = T.cast(arg5, T.int32)
    with T.Kernel(v8, v9, v10, threads=256) as (block_x, block_y, block_z):
        v11 = 15
        v12 = 4
        v13 = 0.0
        v14 = 16
        v15 = 1
        v16 = block_x
        v17 = block_y
        v18 = block_z
        v19 = T.cast(arg8, T.int32)
        v20 = T.cast(arg4, T.int32)
        v21 = v17 * arg5
        v22 = arg7 - arg8
        v23 = v22 + v15
        v24 = v21 * v23
        v25 = arg6 - arg8
        v26 = v25 + v15
        v27 = v24 * v26
        v28 = T.cast(v27, T.int32)
        v29 = v18 * v23
        v30 = v29 * v26
        v31 = T.cast(v30, T.int32)
        v32 = v28 + v31
        v33 = v25 + v14
        v34 = T.truncdiv(v33, v14)
        v35 = v16 // v34
        v36 = v35 * v14
        v38 = v16 % v34
        v39 = v38 * v14
        # v41 = ptr(arg2, _40)
        v44 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v44[i0] = (0.0)
        for v43 in T.serial(0, v20):
            v46 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v46[i0] = v44[i0]
            for v45 in T.serial(0, v19):
                v48 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    v48[i0] = v46[i0]
                for v47 in T.serial(0, v19):
                    v49 = v17 * arg4
                    v50 = v49 * arg7
                    v51 = v50 * arg6
                    v52 = T.cast(v51, T.int32)
                    v53 = v47 + v52
                    v54 = T.cast(arg7, T.int32)
                    v55 = v43 * v54
                    v56 = T.cast(arg6, T.int32)
                    v57 = v55 * v56
                    # v58 = ptr(arg0, _74)
                    v59 = T.cast(v18, T.int32)
                    v60 = v59 * v20
                    v61 = v60 * v19
                    v62 = v61 * v19
                    v63 = v47 + v62
                    v64 = v45 * v19
                    v65 = v63 + v64
                    v66 = v43 * v19
                    v67 = v66 * v19
                    v68 = v65 + v67
                    # v69 = ptr(arg1, v68)
                    for i0 in T.Parallel(256):
                        v48[i0] = (T.if_then_else(((((v36) + (T.cast(((0 + i0) >> (4)), T.int32))) < (v23)) & (((v39) + (T.cast(((0 + i0) & (15)), T.int32))) < (v26))), (v48[i0] + ((T.if_then_else(((((v36) + (T.cast(((0 + i0) >> (4)), T.int32))) < (v23)) & (((v39) + (T.cast(((0 + i0) & (15)), T.int32))) < (v26))), arg0[((((v53) + (T.cast(((v39) + (T.cast(((0 + i0) & (15)), T.int32))), T.int32))) + (v57)) + (((v45) + (T.cast(((v36) + (T.cast(((0 + i0) >> (4)), T.int32))), T.int32))) * (v56)))], 0)) * (T.if_then_else(((((v36) + (T.cast(((0 + i0) >> (4)), T.int32))) < (v23)) & (((v39) + (T.cast(((0 + i0) & (15)), T.int32))) < (v26))), arg1[v68], 0)))), v48[i0]))
                for i0 in T.Parallel(256):
                    v46[i0] = (T.if_then_else(((((v36) + (T.cast(((0 + i0) >> (4)), T.int32))) < (v23)) & (((v39) + (T.cast(((0 + i0) & (15)), T.int32))) < (v26))), v48[i0], v46[i0]))
            for i0 in T.Parallel(256):
                v44[i0] = (T.if_then_else(((((v36) + (T.cast(((0 + i0) >> (4)), T.int32))) < (v23)) & (((v39) + (T.cast(((0 + i0) & (15)), T.int32))) < (v26))), v46[i0], v44[i0]))
        for i0 in T.Parallel(256):
            if ((((v36) + (T.cast(((0 + i0) >> (4)), T.int32))) < (v23)) & (((v39) + (T.cast(((0 + i0) & (15)), T.int32))) < (v26))):
                arg2[(((v32) + (T.cast((((v36) + (T.cast(((0 + i0) >> (4)), T.int32))) * (v26)), T.int32))) + (T.cast(((v39) + (T.cast(((0 + i0) & (15)), T.int32))), T.int32)))] = v44[i0]

_compiled_launch_hecbench_master_convolution3d_s3_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_convolution3d_s3_f32
    if _compiled_launch_hecbench_master_convolution3d_s3_f32 is None:
        _compiled_launch_hecbench_master_convolution3d_s3_f32 = tilelang.compile(launch_hecbench_master_convolution3d_s3_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_convolution3d_s3_f32(*args)

