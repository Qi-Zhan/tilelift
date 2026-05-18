import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")
D4_0 = T.dynamic("D4_0")
D5_0 = T.dynamic("D5_0")

@T.prim_func
def launch_hecbench_master_layernorm_forward0_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.Tensor((D4_0,), T.float32), arg5: T.Tensor((D5_0,), T.float32), arg6: T.int32, arg7: T.int32):
    v0 = T.cast(arg6, T.int32)
    with T.Kernel(v0, threads=128) as block_x:
        v1 = -1024
        v2 = 256
        v3 = 1.0
        v4 = 0
        v5 = 4
        v6 = 1023
        v7 = -4
        v8 = 3
        v9 = 2
        v10 = 1
        v11 = True
        v12 = 4
        v13 = 128
        v14 = 9.99999974E-6
        v15 = 0
        v16 = 4
        v17 = 32
        v18 = 1024
        v19 = block_x
        v20 = T.cast(v19, T.int32)
        v21 = T.cast(arg7, T.int32)
        v22 = T.cast(arg7, T.float32)
        v23 = T.alloc_shared((1,), T.float32)
        v24 = T.alloc_shared((1,), T.float32)
        v25 = v19 * arg7
        v26 = T.cast(v25, T.int32)
        v27 = T.alloc_shared((256,), T.float32)
        v28 = T.alloc_shared((1024,), T.float32)
        # v32 = ptr(v27, _10)
        for v34 in T.serial(0, ((v21 + 1023) // 1024)):
            for v38 in T.serial(0, 4):
                # v41 = ptr(arg3, _73)
                for i0 in T.Parallel(256):
                    if ((v34) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                        v27[(0 + i0)] = ((T.if_then_else(((v34) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v27[(0 + i0)], 0)) + (T.if_then_else(((v34) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), arg3[((((((0 + i0) * (4)) + (v38)) + ((v34) * (1024))) + ((v20) * (v21))) + ((((0 + i0) + ((v38) // (4))) // (256)) * (-1024)))], 0)))
        # v42 = ptr(v24, v4)
        v43 = T.alloc_fragment((), T.float32)
        v43 = v24[v4]
        v44 = v43 / v22
        # v45 = ptr(arg1, v20)
        v47 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v47[i0] = v44
        for i0 in T.Parallel(256):
            if ((0 + i0) == 0):
                arg1[v20] = v47[i0]
        for v48 in T.serial(0, ((v21 + 1023) // 1024)):
            for v52 in T.serial(0, 4):
                # v55 = ptr(arg3, _73)
                v56 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    v56[i0] = (T.if_then_else(((v48) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), arg3[((((((0 + i0) * (4)) + (v52)) + ((v48) * (1024))) + ((v20) * (v21))) + ((((0 + i0) + ((v52) // (4))) // (256)) * (-1024)))], 0)) - v47[i0]
                for i0 in T.Parallel(256):
                    if ((v48) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                        v27[(0 + i0)] = ((T.if_then_else(((v48) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v27[(0 + i0)], 0)) + (v56[i0] * v56[i0]))
        # v57 = ptr(v23, v4)
        v59 = T.alloc_fragment((), T.float32)
        v59 = v24[v4]
        v60 = v59 / v22
        v61 = T.alloc_fragment((), T.float32)
        v61 = v23[v4]
        v62 = v61 / v22
        v63 = v62 + v14
        v64 = T.sqrt(v63)
        v65 = v3 / v64
        # v67 = ptr(arg2, v20)
        v69 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v69[i0] = v65
        for i0 in T.Parallel(256):
            if (((T.cast((0 + i0), T.int32)) == (0)) & (True)):
                arg2[v20] = v69[i0]
        # v70 = ptr(v28, _23)
        # v71 = ptr(v28, v10)
        # v72 = ptr(v28, v9)
        # v73 = ptr(v28, v8)
        for v74 in T.serial(0, ((v21 + 1023) // 1024)):
            v78 = v74 * v18
            # v80 = ptr(v28, _74)
            # v83 = ptr(arg3, _97)
            # v84 = ptr(arg4, _107)
            # v85 = ptr(arg5, _107)
            for i0, i1 in T.Parallel(256, 4):
                if ((((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))))):
                    v28[(((((0 + i0) * (4)))) + (((0 + i1))))] = (((((T.if_then_else(((((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))))), arg3[((((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v74))) * (((1024))))) + ((v20) * (((v21))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)) - (v60)) * ((v69[i0]))) * (T.if_then_else(((((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))))), arg4[(((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v74))) * (((1024))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0))) + (T.if_then_else(((((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))))), arg5[(((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v74))) * (((1024))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)))
            # v86 = ptr(arg0, _68)
            for i0 in T.Parallel(256):
                if ((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                    arg0[((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v78)) + (v26)) * (4)), T.int64)) // (4))] = (T.if_then_else(((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v28[((0 + i0) * (4))], 0))
            # v87 = ptr(arg0, v10)
            for i0 in T.Parallel(256):
                if ((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                    arg0[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v78)) + (v26)) * (4)), T.int64)) // (4)) + v10)] = (T.if_then_else(((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v28[(((0 + i0) * (4)) + v10)], 0))
            # v88 = ptr(arg0, v9)
            for i0 in T.Parallel(256):
                if ((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                    arg0[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v78)) + (v26)) * (4)), T.int64)) // (4)) + v9)] = (T.if_then_else(((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v28[(((0 + i0) * (4)) + v9)], 0))
            # v89 = ptr(arg0, v8)
            for i0 in T.Parallel(256):
                if ((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                    arg0[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v78)) + (v26)) * (4)), T.int64)) // (4)) + v8)] = (T.if_then_else(((v74) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v28[(((0 + i0) * (4)) + v8)], 0))

_compiled_launch_hecbench_master_layernorm_forward0_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_layernorm_forward0_f32
    if _compiled_launch_hecbench_master_layernorm_forward0_f32 is None:
        _compiled_launch_hecbench_master_layernorm_forward0_f32 = tilelang.compile(launch_hecbench_master_layernorm_forward0_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_layernorm_forward0_f32(*args)

