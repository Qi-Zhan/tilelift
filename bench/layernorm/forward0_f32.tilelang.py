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
        v4 = 4
        v5 = 1023
        v6 = -4
        v7 = 3
        v8 = 2
        v9 = 1
        v10 = True
        v11 = 4
        v12 = 128
        v13 = 9.99999974E-6
        v14 = 0
        v15 = 0.0
        v16 = 4
        v17 = 32
        v18 = 1024
        v19 = block_x
        v20 = T.cast(v19, T.int32)
        v21 = T.cast(arg7, T.int32)
        v22 = T.cast(arg7, T.float32)
        v23 = v19 * arg7
        v24 = T.cast(v23, T.int32)
        v25 = T.alloc_shared((256,), T.float32)
        v26 = T.alloc_shared((1024,), T.float32)
        # v30 = ptr(v25, _8)
        for v33 in T.serial(0, ((v21 + 1023) // 1024)):
            for v37 in T.serial(0, 4):
                # v40 = ptr(arg3, _72)
                for i0 in T.Parallel(256):
                    if ((v33) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                        v25[(0 + i0)] = ((T.if_then_else(((v33) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v25[(0 + i0)], 0)) + (T.if_then_else(((v33) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), arg3[((((((0 + i0) * (4)) + (v37)) + ((v33) * (1024))) + ((v20) * (v21))) + ((((0 + i0) + ((v37) // (4))) // (256)) * (-1024)))], 0)))
        v41 = T.alloc_fragment((256,), T.float32)
        T.copy(v25[0:0 + 256], v41)
        v42 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v42[i0] = v41[i0] + (0.0)
        v43 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v42: TL.Fragment([256], forward_fn=lambda q: (q, 0)), v43: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v42, v43, dim=0, clear=True)
        v44 = v43[0] / v22
        # v45 = ptr(arg1, v20)
        v47 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v47[i0] = v44
        for i0 in T.Parallel(256):
            if ((0 + i0) == 0):
                arg1[v20] = v47[i0]
        for v48 in T.serial(0, ((v21 + 1023) // 1024)):
            for v52 in T.serial(0, 4):
                # v55 = ptr(arg3, _72)
                v56 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    v56[i0] = (T.if_then_else(((v48) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), arg3[((((((0 + i0) * (4)) + (v52)) + ((v48) * (1024))) + ((v20) * (v21))) + ((((0 + i0) + ((v52) // (4))) // (256)) * (-1024)))], 0)) - v47[i0]
                for i0 in T.Parallel(256):
                    if ((v48) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                        v25[(0 + i0)] = ((T.if_then_else(((v48) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v25[(0 + i0)], 0)) + (v56[i0] * v56[i0]))
        v57 = T.alloc_fragment((256,), T.float32)
        T.copy(v25[0:0 + 256], v57)
        v58 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v58[i0] = v57[i0] + (0.0)
        v59 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v58: TL.Fragment([256], forward_fn=lambda q: (q, 0)), v59: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v58, v59, dim=0, clear=True)
        v61 = v59[0] / v22
        v62 = v61 + v13
        v63 = T.sqrt(v62)
        v64 = v3 / v63
        # v66 = ptr(arg2, v20)
        v68 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v68[i0] = v64
        for i0 in T.Parallel(256):
            if (((T.cast((0 + i0), T.int32)) == (0)) & (-1)):
                arg2[v20] = v68[i0]
        # v69 = ptr(v26, _22)
        # v70 = ptr(v26, v9)
        # v71 = ptr(v26, v8)
        # v72 = ptr(v26, v7)
        for v73 in T.serial(0, ((v21 + 1023) // 1024)):
            v77 = v73 * v18
            # v79 = ptr(v26, _73)
            # v82 = ptr(arg3, _96)
            # v83 = ptr(arg4, _107)
            # v84 = ptr(arg5, _107)
            for i0, i1 in T.Parallel(256, 4):
                if ((((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))))):
                    v26[(((((0 + i0) * (4)))) + (((0 + i1))))] = (((((T.if_then_else(((((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))))), arg3[((((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v73))) * (((1024))))) + ((v20) * (((v21))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)) - ((v47[i0]))) * ((v68[i0]))) * (T.if_then_else(((((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))))), arg4[(((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v73))) * (((1024))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0))) + (T.if_then_else(((((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))))), arg5[(((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v73))) * (((1024))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)))
            # v85 = ptr(arg0, _67)
            for i0 in T.Parallel(256):
                if ((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                    arg0[((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v77)) + (v24)) * (4)), T.int64)) // (4))] = (T.if_then_else(((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v26[((0 + i0) * (4))], 0))
            # v86 = ptr(arg0, v9)
            for i0 in T.Parallel(256):
                if ((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                    arg0[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v77)) + (v24)) * (4)), T.int64)) // (4)) + v9)] = (T.if_then_else(((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v26[(((0 + i0) * (4)) + v9)], 0))
            # v87 = ptr(arg0, v8)
            for i0 in T.Parallel(256):
                if ((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                    arg0[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v77)) + (v24)) * (4)), T.int64)) // (4)) + v8)] = (T.if_then_else(((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v26[(((0 + i0) * (4)) + v8)], 0))
            # v88 = ptr(arg0, v7)
            for i0 in T.Parallel(256):
                if ((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))):
                    arg0[(((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v77)) + (v24)) * (4)), T.int64)) // (4)) + v7)] = (T.if_then_else(((v73) < (((((0 + i0) * (-4)) + (v21)) + (1023)) // (1024))), v26[(((0 + i0) * (4)) + v7)], 0))

_compiled_launch_hecbench_master_layernorm_forward0_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_layernorm_forward0_f32
    if _compiled_launch_hecbench_master_layernorm_forward0_f32 is None:
        _compiled_launch_hecbench_master_layernorm_forward0_f32 = tilelang.compile(launch_hecbench_master_layernorm_forward0_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_layernorm_forward0_f32(*args)

