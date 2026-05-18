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
        v5 = 0
        v6 = 4
        v7 = 1023
        v8 = -4
        v9 = 3
        v10 = 2
        v11 = 1
        v12 = 4
        v13 = 128
        v14 = 4
        v15 = 32
        v16 = 1024
        v17 = block_x
        v18 = T.cast(arg3, T.int32)
        v19 = T.cast(arg3, T.float32)
        v20 = T.alloc_shared((1,), T.float32)
        v21 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v17, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v22 = v21 * arg3
        v23 = T.cast(v22, T.int32)
        v24 = T.alloc_shared((256,), T.float32)
        v25 = T.alloc_shared((1024,), T.float32)
        # v29 = ptr(v24, _9)
        for v31 in T.serial(0, ((v18 + 1023) // 1024)):
            for v35 in T.serial(0, 4):
                v36 = T.cast(v17, T.int32)
                # v39 = ptr(arg0, _57)
                v40 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    if ((v31) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                        v40[i0] = arg0[((((((0 + i0) * (4)) + (v35)) + ((v31) * (1024))) + ((v36) * (v18))) + ((((0 + i0) + ((v35) // (4))) // (256)) * (-1024)))]
                    else:
                        v40[i0] = 0
                for i0 in T.Parallel(256):
                    if ((v31) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                        v24[(0 + i0)] = ((T.if_then_else(((v31) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v24[(0 + i0)], 0)) + (v40[i0] * v40[i0]))
        # v41 = ptr(v20, v5)
        v42 = T.alloc_fragment((), T.float32)
        v42 = v20[v5]
        v43 = v42 / v19
        v44 = v43 + arg5
        v45 = T.sqrt(v44)
        v46 = v4 / v45
        # v47 = ptr(v25, _22)
        # v48 = ptr(v25, v11)
        # v49 = ptr(v25, v10)
        # v50 = ptr(v25, v9)
        for v51 in T.serial(0, ((v18 + 1023) // 1024)):
            v55 = v51 * v16
            # v57 = ptr(v25, _57)
            # v60 = ptr(arg0, _81)
            # v61 = ptr(arg1, _88)
            for i0, i1 in T.Parallel(256, 4):
                if ((((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))))):
                    v25[(((((0 + i0) * (4)))) + (((0 + i1))))] = (((T.if_then_else(((((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))))), arg0[((((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v51))) * (((1024))))) + ((T.cast((v17), T.int32)) * (((v18))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)) * (v46)) * (T.if_then_else(((((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))))), arg1[(((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v51))) * (((1024))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)))
            # v62 = ptr(arg2, _51)
            for i0 in T.Parallel(256):
                if ((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                    arg2[((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v55)) + (v23)) * (4)), T.int64)) // (4))] = (T.if_then_else(((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v25[((0 + i0) * (4))], 0))
            # v63 = ptr(arg2, v11)
            for i0 in T.Parallel(256):
                if ((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                    arg2[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v55)) + (v23)) * (4)), T.int64)) // (4)) + v11)] = (T.if_then_else(((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v25[(((0 + i0) * (4)) + v11)], 0))
            # v64 = ptr(arg2, v10)
            for i0 in T.Parallel(256):
                if ((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                    arg2[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v55)) + (v23)) * (4)), T.int64)) // (4)) + v10)] = (T.if_then_else(((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v25[(((0 + i0) * (4)) + v10)], 0))
            # v65 = ptr(arg2, v9)
            for i0 in T.Parallel(256):
                if ((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))):
                    arg2[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v55)) + (v23)) * (4)), T.int64)) // (4)) + v9)] = (T.if_then_else(((v51) < (((((0 + i0) * (-4)) + (v18)) + (1023)) // (1024))), v25[(((0 + i0) * (4)) + v9)], 0))

_compiled_launch_hecbench_master_rmsnorm_two_scan_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_rmsnorm_two_scan_f32
    if _compiled_launch_hecbench_master_rmsnorm_two_scan_f32 is None:
        _compiled_launch_hecbench_master_rmsnorm_two_scan_f32 = tilelang.compile(launch_hecbench_master_rmsnorm_two_scan_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_rmsnorm_two_scan_f32(*args)

