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
        v1 = 1.0
        v2 = 0
        v3 = 4
        v4 = 1023
        v5 = -4
        v6 = 3
        v7 = 2
        v8 = 1
        v9 = True
        v10 = 4
        v11 = 128
        v12 = 9.99999974E-6
        v13 = 0
        v14 = 0.0
        v15 = 4
        v16 = 32
        v17 = 1024
        v18 = block_x
        v19 = T.cast(v18, T.int32)
        v20 = T.cast(arg7, T.int32)
        v21 = T.cast(arg7, T.float32)
        v22 = v18 * arg7
        v23 = T.cast(v22, T.int32)
        v24 = T.alloc_shared((256,), T.float32)
        v25 = T.alloc_shared((1024,), T.float32)
        v26 = T.alloc_shared((1024,), T.float32)
        v27 = T.alloc_shared((1024,), T.float32)
        v28 = T.alloc_shared((1024,), T.float32)
        # v32 = ptr(v24, _11)
        for i0 in T.Parallel(256):
            v24[(0 + i0)] = (0.0)
        # v35 = ptr(v25, _25)
        # v36 = ptr(v25, v8)
        # v37 = ptr(v25, v7)
        # v38 = ptr(v25, v6)
        for v39 in T.serial(0, ((v20 + 1023) // 1024)):
            v43 = v39 * v17
            # v45 = ptr(arg3, _83)
            for i0 in T.Parallel(256):
                if ((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[((0 + i0) * (4))] = (T.if_then_else(((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[(T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v43)) + (v23)) * (4)), T.int64)), (4)))], 0))
            # v46 = ptr(arg3, v8)
            for i0 in T.Parallel(256):
                if ((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v8)] = (T.if_then_else(((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v43)) + (v23)) * (4)), T.int64)), (4))) + v8)], 0))
            # v47 = ptr(arg3, v7)
            for i0 in T.Parallel(256):
                if ((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v7)] = (T.if_then_else(((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v43)) + (v23)) * (4)), T.int64)), (4))) + v7)], 0))
            # v48 = ptr(arg3, v6)
            for i0 in T.Parallel(256):
                if ((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v6)] = (T.if_then_else(((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v43)) + (v23)) * (4)), T.int64)), (4))) + v6)], 0))
            for v49 in T.serial(0, 4):
                # v50 = ptr(v25, _93)
                for i0 in T.Parallel(256):
                    if ((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                        v24[(0 + i0)] = ((T.if_then_else(((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), v24[(0 + i0)], 0)) + (T.if_then_else(((v39) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), v25[(((0 + i0) * (4)) + (v49))], 0)))
        v51 = T.alloc_fragment((256,), T.float32)
        T.copy(v24[0:0 + 256], v51)
        v52 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v52[i0] = v51[i0] + (0.0)
        v54 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v52: TL.Fragment([256], forward_fn=lambda q: (q % 256, q // 256)), v54: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v52, v54, dim=0, clear=True)
        v55 = v54[0] * T.ieee_frcp(v21)
        # v56 = ptr(arg1, v19)
        v58 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v58[i0] = v55
        for i0 in T.Parallel(256):
            if ((0) == (0 + i0)):
                arg1[v19] = v58[i0]
        for i0 in T.Parallel(256):
            v24[(0 + i0)] = (0.0)
        for v59 in T.serial(0, ((v20 + 1023) // 1024)):
            v63 = v59 * v17
            # v65 = ptr(arg3, _83)
            for i0 in T.Parallel(256):
                if ((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[((0 + i0) * (4))] = (T.if_then_else(((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[(T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v63)) + (v23)) * (4)), T.int64)), (4)))], 0))
            # v66 = ptr(arg3, v8)
            for i0 in T.Parallel(256):
                if ((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v8)] = (T.if_then_else(((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v63)) + (v23)) * (4)), T.int64)), (4))) + v8)], 0))
            # v67 = ptr(arg3, v7)
            for i0 in T.Parallel(256):
                if ((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v7)] = (T.if_then_else(((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v63)) + (v23)) * (4)), T.int64)), (4))) + v7)], 0))
            # v68 = ptr(arg3, v6)
            for i0 in T.Parallel(256):
                if ((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v6)] = (T.if_then_else(((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v63)) + (v23)) * (4)), T.int64)), (4))) + v6)], 0))
            for v69 in T.serial(0, 4):
                # v70 = ptr(v25, _93)
                v71 = T.alloc_fragment((256,), T.float32)
                for i0 in T.Parallel(256):
                    v71[i0] = (T.if_then_else(((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), v25[(((0 + i0) * (4)) + (v69))], 0)) - v58[i0]
                for i0 in T.Parallel(256):
                    if ((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                        v24[(0 + i0)] = ((T.if_then_else(((v59) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), v24[(0 + i0)], 0)) + (v71[i0] * v71[i0]))
        v72 = T.alloc_fragment((256,), T.float32)
        T.copy(v24[0:0 + 256], v72)
        v73 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v73[i0] = v72[i0] + (0.0)
        v74 = T.alloc_fragment((1,), T.float32)
        T.annotate_layout({v73: TL.Fragment([256], forward_fn=lambda q: (q % 256, q // 256)), v74: TL.Fragment([1], forward_fn=lambda p, rep: (rep, 0), replicate=256)})
        T.reduce_sum(v73, v74, dim=0, clear=True)
        v76 = v74[0] * T.ieee_frcp(v21)
        v77 = v76 + v12
        v78 = T.sqrt(v77)
        v79 = v1 * T.ieee_frcp(v78)
        # v81 = ptr(arg2, v19)
        v83 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v83[i0] = v79
        for i0 in T.Parallel(256):
            if (((T.cast((0 + i0), T.int32)) == (0)) & (True)):
                arg2[v19] = v83[i0]
        # v84 = ptr(v27, _25)
        # v85 = ptr(v27, v8)
        # v86 = ptr(v27, v7)
        # v87 = ptr(v27, v6)
        # v88 = ptr(v28, _25)
        # v89 = ptr(v28, v8)
        # v90 = ptr(v28, v7)
        # v91 = ptr(v28, v6)
        # v92 = ptr(v26, _25)
        # v93 = ptr(v26, v8)
        # v94 = ptr(v26, v7)
        # v95 = ptr(v26, v6)
        for v96 in T.serial(0, ((v20 + 1023) // 1024)):
            v100 = v96 * v17
            # v102 = ptr(arg3, _83)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[((0 + i0) * (4))] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[(T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) + (v23)) * (4)), T.int64)), (4)))], 0))
            # v103 = ptr(arg3, v8)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v8)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) + (v23)) * (4)), T.int64)), (4))) + v8)], 0))
            # v104 = ptr(arg3, v7)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v7)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) + (v23)) * (4)), T.int64)), (4))) + v7)], 0))
            # v105 = ptr(arg3, v6)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v25[(((0 + i0) * (4)) + v6)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg3[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) + (v23)) * (4)), T.int64)), (4))) + v6)], 0))
            # v106 = ptr(arg4, _94)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v27[((0 + i0) * (4))] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg4[(T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) * (4)), T.int64)), (4)))], 0))
            # v107 = ptr(arg4, v8)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v27[(((0 + i0) * (4)) + v8)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg4[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) * (4)), T.int64)), (4))) + v8)], 0))
            # v108 = ptr(arg4, v7)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v27[(((0 + i0) * (4)) + v7)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg4[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) * (4)), T.int64)), (4))) + v7)], 0))
            # v109 = ptr(arg4, v6)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v27[(((0 + i0) * (4)) + v6)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg4[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) * (4)), T.int64)), (4))) + v6)], 0))
            # v110 = ptr(arg5, _94)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v28[((0 + i0) * (4))] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg5[(T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) * (4)), T.int64)), (4)))], 0))
            # v111 = ptr(arg5, v8)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v28[(((0 + i0) * (4)) + v8)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg5[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) * (4)), T.int64)), (4))) + v8)], 0))
            # v112 = ptr(arg5, v7)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v28[(((0 + i0) * (4)) + v7)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg5[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) * (4)), T.int64)), (4))) + v7)], 0))
            # v113 = ptr(arg5, v6)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    v28[(((0 + i0) * (4)) + v6)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), arg5[((T.truncdiv((T.cast((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) * (4)), T.int64)), (4))) + v6)], 0))
            # v114 = ptr(v26, _116)
            # v115 = ptr(v25, _116)
            # v116 = ptr(v27, _116)
            # v117 = ptr(v28, _116)
            for i0, i1 in T.Parallel(256, 4):
                if ((((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))))):
                    v26[(((((0 + i0) * (4)))) + (((0 + i1))))] = (((((T.if_then_else(((((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))))), v25[(((((0 + i0) * (4)))) + (((0 + i1))))], 0)) - ((v58[i0]))) * ((v83[i0]))) * (T.if_then_else(((((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))))), v27[(((((0 + i0) * (4)))) + (((0 + i1))))], 0))) + (T.if_then_else(((((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))))), v28[(((((0 + i0) * (4)))) + (((0 + i1))))], 0)))
            # v118 = ptr(arg0, _83)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    arg0[(T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) + (v23)) * (4)), T.int64)), (4)))] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), v26[((0 + i0) * (4))], 0))
            # v119 = ptr(arg0, v8)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) + (v23)) * (4)), T.int64)), (4))) + v8)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), v26[(((0 + i0) * (4)) + v8)], 0))
            # v120 = ptr(arg0, v7)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) + (v23)) * (4)), T.int64)), (4))) + v7)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), v26[(((0 + i0) * (4)) + v7)], 0))
            # v121 = ptr(arg0, v6)
            for i0 in T.Parallel(256):
                if ((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))):
                    arg0[((T.truncdiv((T.cast(((((T.cast(((((T.cast((0 + i0), T.int32)) // (32)) * (128)) + (((T.cast((0 + i0), T.int32)) % (32)) * (4))), T.int32)) + (v100)) + (v23)) * (4)), T.int64)), (4))) + v6)] = (T.if_then_else(((v96) < (T.truncdiv(((((0 + i0) * (-4)) + (v20)) + (1023)), (1024)))), v26[(((0 + i0) * (4)) + v6)], 0))

_compiled_launch_hecbench_master_layernorm_forward0_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_layernorm_forward0_f32
    if _compiled_launch_hecbench_master_layernorm_forward0_f32 is None:
        _compiled_launch_hecbench_master_layernorm_forward0_f32 = tilelang.compile(launch_hecbench_master_layernorm_forward0_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_layernorm_forward0_f32(*args)

