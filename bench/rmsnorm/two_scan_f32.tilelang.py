import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_rmsnorm_two_scan_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int64, arg4: T.int64, arg5: T.float32):
    v0 = T.reinterpret(T.cast(arg4, T.uint32), T.int32)
    v1 = T.cast(v0, T.int32)
    with T.Kernel(v1, threads=128) as block_x:
        v2 = -1024
        v3 = 256
        v4 = 1.0
        v5 = 4
        v6 = 1023
        v7 = -4
        v8 = 3
        v9 = 2
        v10 = 1
        v11 = 4
        v12 = 128
        v13 = 0.0
        v14 = 4
        v15 = 32
        v16 = 1024
        v17 = block_x
        v18 = T.cast(arg3, T.int32)
        v19 = T.cast(arg3, T.float32)
        v20 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v17, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v21 = v20 * arg3
        v22 = T.cast(v21, T.int32)
        v23 = T.alloc_shared((256,), T.float32)
        v24 = T.alloc_shared((1024,), T.float32)
        # v28 = ptr(v23, _8)
        for v31 in T.serial(0, ((v18 + 1023) // 1024)):
            for v35 in T.serial(0, 4):
                v36 = T.cast(v17, T.int32)
                # v39 = ptr(arg0, _58)
                v40 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    if ((v31) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                        v40[i0] = arg0[((((((0 + i0) * (4)) + (v35)) + ((v31) * (1024))) + ((v36) * (v18))) + ((((0 + i0) + ((v35) // (4))) // (256)) * (-1024)))]
                    else:
                        v40[i0] = 0
                for i0 in T.Parallel(256):
                    if ((v31) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                        v23[(0 + i0)] = ((T.if_then_else(((v31) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v23[(0 + i0)], 0)) + (v40[i0] * v40[i0]))
        v41 = T.alloc_fragment((256,), T.float32)
        T.copy(v23[0:0 + 256], v41)
        v42 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v42[i0] = v41[i0] + (0.0)
        v43 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v42: TL.Fragment([256], forward_fn=lambda q: (q, 0)), v43: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v42, v43, dim=0, clear=True)
        v44 = v43[0] / v19
        v45 = v44 + arg5
        v46 = T.sqrt(v45)
        v47 = v4 / v46
        # v48 = ptr(v24, _22)
        # v49 = ptr(v24, v10)
        # v50 = ptr(v24, v9)
        # v51 = ptr(v24, v8)
        for v52 in T.serial(0, ((v18 + 1023) // 1024)):
            v56 = v52 * v16
            # v58 = ptr(v24, _58)
            # v61 = ptr(arg0, _82)
            # v62 = ptr(arg1, _89)
            for i0, i1 in T.Parallel(256, 4):
                if ((((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))))):
                    v24[(((((0 + i0) * (4)))) + (((0 + i1))))] = (((T.if_then_else(((((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))))), arg0[((((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v52))) * (((1024))))) + ((T.cast((v17), T.int32)) * (((v18))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)) * (v47)) * (T.if_then_else(((((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))))), arg1[(((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v52))) * (((1024))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)))
            # v63 = ptr(arg2, _52)
            for i0 in T.Parallel(256):
                if ((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                    arg2[((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v56)) + (v22)) * (4)), T.int64)) // (4))] = (T.if_then_else(((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v24[((0 + i0) * (4))], 0))
            # v64 = ptr(arg2, v10)
            for i0 in T.Parallel(256):
                if ((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                    arg2[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v56)) + (v22)) * (4)), T.int64)) // (4)) + v10)] = (T.if_then_else(((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v24[(((0 + i0) * (4)) + v10)], 0))
            # v65 = ptr(arg2, v9)
            for i0 in T.Parallel(256):
                if ((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                    arg2[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v56)) + (v22)) * (4)), T.int64)) // (4)) + v9)] = (T.if_then_else(((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v24[(((0 + i0) * (4)) + v9)], 0))
            # v66 = ptr(arg2, v8)
            for i0 in T.Parallel(256):
                if ((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                    arg2[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v56)) + (v22)) * (4)), T.int64)) // (4)) + v8)] = (T.if_then_else(((v52) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v24[(((0 + i0) * (4)) + v8)], 0))

_compiled_launch_hecbench_master_rmsnorm_two_scan_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_rmsnorm_two_scan_f32
    if _compiled_launch_hecbench_master_rmsnorm_two_scan_f32 is None:
        _compiled_launch_hecbench_master_rmsnorm_two_scan_f32 = tilelang.compile(launch_hecbench_master_rmsnorm_two_scan_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_rmsnorm_two_scan_f32(*args)

