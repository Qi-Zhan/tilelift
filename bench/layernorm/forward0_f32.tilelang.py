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
    with T.Kernel(v0, threads=256) as block_x:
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
        v16 = 0.0
        v17 = 4
        v18 = 32
        v19 = 1024
        v20 = block_x
        v21 = T.cast(v20, T.int32)
        v22 = T.cast(arg7, T.int32)
        v23 = T.cast(arg7, T.float32)
        v24 = v20 * arg7
        v25 = T.cast(v24, T.int32)
        v26 = T.alloc_shared((1024,), T.float32)
        v33 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v33[i0] = (0.0)
        for v32 in T.serial(0, ((v22 + 1023) // 1024)):
            v38 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v38[i0] = v33[i0]
            for v37 in T.serial(0, 4):
                # v41 = ptr(arg3, _72)
                for i0 in T.Parallel(256):
                    v38[i0] = (T.if_then_else(((v32) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))), (v38[i0] + (T.if_then_else(((v32) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))), arg3[((((((0 + i0) * (4)) + (v37)) + ((v32) * (1024))) + ((v21) * (v22))) + ((((0 + i0) + ((v37) // (4))) // (256)) * (-1024)))], 0))), v38[i0]))
            for i0 in T.Parallel(256):
                v33[i0] = v38[i0]
        v42 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v42[i0] = v33[i0] + (0.0)
        v44 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v42: TL.Fragment([256], forward_fn=lambda q: (q % 256, q // 256)), v44: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v42, v44, dim=0, clear=True)
        v45 = v44[0] * T.ieee_frcp(v23)
        # v46 = ptr(arg1, v21)
        v48 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v48[i0] = v45
        for i0 in T.Parallel(256):
            if ((0) == (0 + i0)):
                arg1[v21] = v48[i0]
        v50 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v50[i0] = (0.0)
        for v49 in T.serial(0, ((v22 + 1023) // 1024)):
            v55 = T.alloc_fragment((256,), T.float32)
            for i0 in T.Parallel(256):
                v55[i0] = v50[i0]
            for v54 in T.serial(0, 4):
                # v58 = ptr(arg3, _72)
                v59 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    v59[i0] = (T.if_then_else(((v49) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))), arg3[((((((0 + i0) * (4)) + (v54)) + ((v49) * (1024))) + ((v21) * (v22))) + ((((0 + i0) + ((v54) // (4))) // (256)) * (-1024)))], 0)) - v48[i0]
                for i0 in T.Parallel(256):
                    v55[i0] = (T.if_then_else(((v49) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))), (v55[i0] + (v59[i0] * v59[i0])), v55[i0]))
            for i0 in T.Parallel(256):
                v50[i0] = v55[i0]
        v60 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v60[i0] = v50[i0] + (0.0)
        v61 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v60: TL.Fragment([256], forward_fn=lambda q: (q % 256, q // 256)), v61: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v60, v61, dim=0, clear=True)
        v63 = v61[0] * T.ieee_frcp(v23)
        v64 = v63 + v14
        v65 = T.sqrt(v64)
        v66 = v3 * T.ieee_frcp(v65)
        # v68 = ptr(arg2, v21)
        v70 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v70[i0] = v66
        for i0 in T.Parallel(256):
            if (((T.cast((0 + i0), T.int32)) == (0)) & (True)):
                arg2[v21] = v70[i0]
        # v71 = ptr(v26, _20)
        # v72 = ptr(v26, v10)
        # v73 = ptr(v26, v9)
        # v74 = ptr(v26, v8)
        for v75 in T.serial(0, ((v22 + 1023) // 1024)):
            v79 = v75 * v19
            # v81 = ptr(v26, _72)
            # v84 = ptr(arg3, _95)
            # v85 = ptr(arg4, _106)
            # v86 = ptr(arg5, _106)
            for i0, i1 in T.Parallel(256, 4):
                if ((((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))))):
                    v26[(((((0 + i0) * (4)))) + (((0 + i1))))] = (((((T.if_then_else(((((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))))), arg3[((((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v75))) * (((1024))))) + ((v21) * (((v22))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)) - ((v48[i0]))) * ((v70[i0]))) * (T.if_then_else(((((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))))), arg4[(((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v75))) * (((1024))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0))) + (T.if_then_else(((((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))))), arg5[(((((((0 + i0) * (4)))) + (((0 + i1)))) + ((((v75))) * (((1024))))) + ((((((0 + i0))) + ((((0 + i1))) // (((4))))) // (256)) * (-1024)))], 0)))
            # v87 = ptr(arg0, _66)
            for i0 in T.Parallel(256):
                if ((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))):
                    arg0[(T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v79)) + (v25)) * (4)), T.int64)), (4)))] = (T.if_then_else(((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))), v26[((0 + i0) * (4))], 0))
            # v88 = ptr(arg0, v10)
            for i0 in T.Parallel(256):
                if ((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))):
                    arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v79)) + (v25)) * (4)), T.int64)), (4))) + v10)] = (T.if_then_else(((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))), v26[(((0 + i0) * (4)) + v10)], 0))
            # v89 = ptr(arg0, v9)
            for i0 in T.Parallel(256):
                if ((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))):
                    arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v79)) + (v25)) * (4)), T.int64)), (4))) + v9)] = (T.if_then_else(((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))), v26[(((0 + i0) * (4)) + v9)], 0))
            # v90 = ptr(arg0, v8)
            for i0 in T.Parallel(256):
                if ((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))):
                    arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v79)) + (v25)) * (4)), T.int64)), (4))) + v8)] = (T.if_then_else(((v75) < (T.truncdiv(((((0 + i0) * (-4)) + (v22)) + (1023)), (1024)))), v26[(((0 + i0) * (4)) + v8)], 0))

_compiled_launch_hecbench_master_layernorm_forward0_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_layernorm_forward0_f32
    if _compiled_launch_hecbench_master_layernorm_forward0_f32 is None:
        _compiled_launch_hecbench_master_layernorm_forward0_f32 = tilelang.compile(launch_hecbench_master_layernorm_forward0_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_layernorm_forward0_f32(*args)

