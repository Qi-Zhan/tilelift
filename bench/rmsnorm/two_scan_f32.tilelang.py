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
    with T.Kernel(v1, threads=256) as block_x:
        v2 = 1.0
        v3 = 4
        v4 = 1023
        v5 = -4
        v6 = 3
        v7 = 2
        v8 = 1
        v9 = 4
        v10 = 128
        v11 = 0.0
        v12 = 4
        v13 = 32
        v14 = 1024
        v15 = block_x
        v16 = T.cast(arg3, T.int32)
        v17 = T.cast(arg3, T.float32)
        v18 = T.cast(T.reinterpret(T.cast(T.reinterpret(T.cast(v15, T.uint32), T.int32), T.uint32), T.int32), T.int64)
        v19 = v18 * arg3
        v20 = T.cast(v19, T.int32)
        v21 = T.alloc_shared((256,), T.float32)
        v22 = T.alloc_shared((1024,), T.float32)
        v23 = T.alloc_shared((1024,), T.float32)
        v24 = T.alloc_shared((1024,), T.float32)
        # v28 = ptr(v21, _10)
        for i0 in T.Parallel(256):
            v21[(0 + i0)] = (0.0)
        # v31 = ptr(v22, _24)
        # v32 = ptr(v22, v8)
        # v33 = ptr(v22, v7)
        # v34 = ptr(v22, v6)
        for v35 in T.serial(0, ((v16 + 1023) // 1024)):
            v39 = v35 * v14
            # v41 = ptr(arg0, _62)
            for i0 in T.Parallel(256):
                if ((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v22[((0 + i0) * (4))] = (T.if_then_else(((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg0[(T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v39)) + (v20)) * (4)), T.int64)), (4)))], 0))
            # v42 = ptr(arg0, v8)
            for i0 in T.Parallel(256):
                if ((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v22[(((0 + i0) * (4)) + v8)] = (T.if_then_else(((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v39)) + (v20)) * (4)), T.int64)), (4))) + v8)], 0))
            # v43 = ptr(arg0, v7)
            for i0 in T.Parallel(256):
                if ((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v22[(((0 + i0) * (4)) + v7)] = (T.if_then_else(((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v39)) + (v20)) * (4)), T.int64)), (4))) + v7)], 0))
            # v44 = ptr(arg0, v6)
            for i0 in T.Parallel(256):
                if ((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v22[(((0 + i0) * (4)) + v6)] = (T.if_then_else(((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v39)) + (v20)) * (4)), T.int64)), (4))) + v6)], 0))
            for v45 in T.serial(0, 4):
                # v46 = ptr(v22, _72)
                v47 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    if ((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                        v47[i0] = v22[(((0 + i0) * (4)) + (v45))]
                    else:
                        v47[i0] = 0
                for i0 in T.Parallel(256):
                    if ((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                        v21[(0 + i0)] = ((T.if_then_else(((v35) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), v21[(0 + i0)], 0)) + (v47[i0] * v47[i0]))
        v48 = T.alloc_fragment((256,), T.float32)
        T.copy(v21[0:0 + 256], v48)
        v49 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v49[i0] = v48[i0] + (0.0)
        v50 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v49: TL.Fragment([256], forward_fn=lambda q: (q % 256, q // 256)), v50: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v49, v50, dim=0, clear=True)
        v51 = v50[0] * T.ieee_frcp(v17)
        v52 = v51 + arg5
        v53 = T.sqrt(v52)
        v54 = v2 * T.ieee_frcp(v53)
        # v55 = ptr(v23, _24)
        # v56 = ptr(v23, v8)
        # v57 = ptr(v23, v7)
        # v58 = ptr(v23, v6)
        # v59 = ptr(v24, _24)
        # v60 = ptr(v24, v8)
        # v61 = ptr(v24, v7)
        # v62 = ptr(v24, v6)
        for v63 in T.serial(0, ((v16 + 1023) // 1024)):
            v67 = v63 * v14
            # v69 = ptr(arg0, _62)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v22[((0 + i0) * (4))] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg0[(T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) + (v20)) * (4)), T.int64)), (4)))], 0))
            # v70 = ptr(arg0, v8)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v22[(((0 + i0) * (4)) + v8)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) + (v20)) * (4)), T.int64)), (4))) + v8)], 0))
            # v71 = ptr(arg0, v7)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v22[(((0 + i0) * (4)) + v7)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) + (v20)) * (4)), T.int64)), (4))) + v7)], 0))
            # v72 = ptr(arg0, v6)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v22[(((0 + i0) * (4)) + v6)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) + (v20)) * (4)), T.int64)), (4))) + v6)], 0))
            # v73 = ptr(arg1, _73)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v23[((0 + i0) * (4))] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg1[(T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) * (4)), T.int64)), (4)))], 0))
            # v74 = ptr(arg1, v8)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v23[(((0 + i0) * (4)) + v8)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg1[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) * (4)), T.int64)), (4))) + v8)], 0))
            # v75 = ptr(arg1, v7)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v23[(((0 + i0) * (4)) + v7)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg1[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) * (4)), T.int64)), (4))) + v7)], 0))
            # v76 = ptr(arg1, v6)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    v23[(((0 + i0) * (4)) + v6)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), arg1[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) * (4)), T.int64)), (4))) + v6)], 0))
            # v77 = ptr(v24, _87)
            # v78 = ptr(v22, _87)
            # v79 = ptr(v23, _87)
            for i0, i1 in T.Parallel(256, 4):
                if ((((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))))):
                    v24[(((((0 + i0) * (4)))) + (((0 + i1))))] = (((T.if_then_else(((((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))))), v22[(((((0 + i0) * (4)))) + (((0 + i1))))], 0)) * (v54)) * (T.if_then_else(((((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))))), v23[(((((0 + i0) * (4)))) + (((0 + i1))))], 0)))
            # v80 = ptr(arg2, _62)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    arg2[(T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) + (v20)) * (4)), T.int64)), (4)))] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), v24[((0 + i0) * (4))], 0))
            # v81 = ptr(arg2, v8)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    arg2[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) + (v20)) * (4)), T.int64)), (4))) + v8)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), v24[(((0 + i0) * (4)) + v8)], 0))
            # v82 = ptr(arg2, v7)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    arg2[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) + (v20)) * (4)), T.int64)), (4))) + v7)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), v24[(((0 + i0) * (4)) + v7)], 0))
            # v83 = ptr(arg2, v6)
            for i0 in T.Parallel(256):
                if ((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))):
                    arg2[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v67)) + (v20)) * (4)), T.int64)), (4))) + v6)] = (T.if_then_else(((v63) < (T.truncdiv(((((0 + i0) * (-4)) + (v16)) + (1023)), (1024)))), v24[(((0 + i0) * (4)) + v6)], 0))

_compiled_launch_hecbench_master_rmsnorm_two_scan_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_rmsnorm_two_scan_f32
    if _compiled_launch_hecbench_master_rmsnorm_two_scan_f32 is None:
        _compiled_launch_hecbench_master_rmsnorm_two_scan_f32 = tilelang.compile(launch_hecbench_master_rmsnorm_two_scan_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_rmsnorm_two_scan_f32(*args)

