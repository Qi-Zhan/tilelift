import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x8_sliced_k_f32x4(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 127
    v1 = 128
    v2 = arg4 + v0
    v3 = v2 // v1
    v4 = arg3 + v0
    v5 = v4 // v1
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = -8
        v9 = -128
        v10 = -64
        v11 = 16
        v12 = 32
        v13 = 1
        v14 = 2
        v15 = 3
        v16 = 4
        v17 = 128
        v18 = 1024
        v19 = 64
        v20 = 8
        v21 = 128
        v22 = 7
        v23 = 4
        v24 = 0.0
        v25 = 8
        v26 = 4
        v27 = 0
        v28 = 2
        v29 = 16
        v30 = block_x
        v31 = block_y
        v32 = arg5 + v22
        v33 = v32 // v25
        v34 = T.cast(v33, T.int32)
        v35 = T.alloc_shared((1024,), T.float32)
        v36 = v31 * v21
        v37 = v30 * v21
        v38 = T.alloc_shared((16384,), T.float32)
        # v42 = ptr(v38, _40)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v38[(((((((((0 + i0))))))) * (1024)) + (((((((((0 + i1))))))) * (64)) + (((((((0 + i3))))) * (8)) + ((((((0 + i2)))))))))] = (0.0)
        v45 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v45[i0, i1, i2, i3] = (0.0)
        v46 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v46[i0, i1, i2, i3] = (0.0)
        v47 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v47[i0, i1, i2, i3] = (0.0)
        v48 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v48[i0, i1, i2, i3] = (0.0)
        v49 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v49[i0, i1, i2, i3] = (0.0)
        v50 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v50[i0, i1, i2, i3] = (0.0)
        v51 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v51[i0, i1, i2, i3] = (0.0)
        v52 = T.alloc_fragment((16, 16, 8, 8), T.float32)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v52[i0, i1, i2, i3] = (0.0)
        for v44 in T.serial(0, v34):
            # v59 = ptr(v35, _65)
            # v61 = ptr(v35, _74)
            # v62 = ptr(v35, v15)
            # v63 = ptr(v35, v14)
            # v64 = ptr(v35, v13)
            v65 = T.cast(v44, T.int32)
            v66 = v65 * v25
            # v67 = ptr(arg0, _91)
            for i0, i1 in T.Parallel(16, 16):
                v35[(((T.cast(((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2)), T.int32)) * (8)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))), T.int32)) * (4)), T.int64)) // (4)))] = (arg0[((T.cast(((T.cast(((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2))) * (arg5)) + ((v66) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))))), T.int32)) * (4)), T.int64)) // (4))])
            # v68 = ptr(arg0, v13)
            for i0, i1 in T.Parallel(16, 16):
                v35[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2)), T.int32)) * (8)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))), T.int32)) * (4)), T.int64)) // (4))) + v13)] = (arg0[(((T.cast(((T.cast(((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2))) * (arg5)) + ((v66) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))))), T.int32)) * (4)), T.int64)) // (4)) + v13)])
            # v69 = ptr(arg0, v14)
            for i0, i1 in T.Parallel(16, 16):
                v35[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2)), T.int32)) * (8)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))), T.int32)) * (4)), T.int64)) // (4))) + v14)] = (arg0[(((T.cast(((T.cast(((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2))) * (arg5)) + ((v66) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))))), T.int32)) * (4)), T.int64)) // (4)) + v14)])
            # v70 = ptr(arg0, v15)
            for i0, i1 in T.Parallel(16, 16):
                v35[((((T.cast(((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2)), T.int32)) * (8)) + ((T.cast(((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))), T.int32)) * (4)), T.int64)) // (4))) + v15)] = (arg0[(((T.cast(((T.cast(((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) // (2))) * (arg5)) + ((v66) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))) % (2)) == (0)), (0), (4))))), T.int32)) * (4)), T.int64)) // (4)) + v15)])
            v72 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v72[i0, i1, i2, i3] = v45[i0, i1, i2, i3]
            v73 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v73[i0, i1, i2, i3] = v46[i0, i1, i2, i3]
            v74 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v74[i0, i1, i2, i3] = v47[i0, i1, i2, i3]
            v75 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v75[i0, i1, i2, i3] = v48[i0, i1, i2, i3]
            v76 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v76[i0, i1, i2, i3] = v49[i0, i1, i2, i3]
            v77 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v77[i0, i1, i2, i3] = v50[i0, i1, i2, i3]
            v78 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v78[i0, i1, i2, i3] = v51[i0, i1, i2, i3]
            v79 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v79[i0, i1, i2, i3] = v52[i0, i1, i2, i3]
            for v71 in T.serial(0, 8):
                v81 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v81[i0, i1, i2, i3] = v72[i0, i1, i2, i3]
                v82 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v82[i0, i1, i2, i3] = v73[i0, i1, i2, i3]
                v83 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v83[i0, i1, i2, i3] = v74[i0, i1, i2, i3]
                v84 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v84[i0, i1, i2, i3] = v75[i0, i1, i2, i3]
                v85 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v85[i0, i1, i2, i3] = v76[i0, i1, i2, i3]
                v86 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v86[i0, i1, i2, i3] = v77[i0, i1, i2, i3]
                v87 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v87[i0, i1, i2, i3] = v78[i0, i1, i2, i3]
                v88 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v88[i0, i1, i2, i3] = v79[i0, i1, i2, i3]
                for v80 in T.serial(0, 8):
                    # v89 = ptr(v35, _107)
                    v91 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v91[i0, i1, i2, i3] = v81[i0, i1, i2, i3]
                    v92 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v92[i0, i1, i2, i3] = v82[i0, i1, i2, i3]
                    v93 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v93[i0, i1, i2, i3] = v83[i0, i1, i2, i3]
                    v94 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v94[i0, i1, i2, i3] = v84[i0, i1, i2, i3]
                    v95 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v95[i0, i1, i2, i3] = v85[i0, i1, i2, i3]
                    v96 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v96[i0, i1, i2, i3] = v86[i0, i1, i2, i3]
                    v97 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v97[i0, i1, i2, i3] = v87[i0, i1, i2, i3]
                    v98 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v98[i0, i1, i2, i3] = v88[i0, i1, i2, i3]
                    for v90 in T.serial(0, 8):
                        v100 = T.cast(v30, T.int32)
                        v108 = T.cast(arg4, T.int32)
                        # v109 = ptr(arg1, _155)
                        v110 = v80 * v20
                        v111 = v110 + v90
                        # v113 = ptr(v38, _166)
                        for i0, i1 in T.Parallel(16, 16):
                            v38[(((((0 + i0))) * (1024)) + (((((0 + i1))) * (64)) + (v111)))] = ((v38[(((((0 + i0))) * (1024)) + (((((0 + i1))) * (64)) + (v111)))]) + ((v35[((((v80) + ((((0 + i1))) * (8))) * (8)) + (v71))]) * (arg1[(((((((((((0 + i0))) * (8)) + ((v71) * (128))) + (v90)) + ((v100) * (128))) + ((((((((0 + i0))) * (2)) + ((v71) * (32))) + ((v90) // (4))) // (16)) * (-64))) + ((((((((0 + i0))) * (8)) + ((v71) * (128))) + (v90)) // (64)) * (64))) + ((((((((((0 + i0))) * (2)) + ((v71) * (32))) + ((v90) // (4))) - ((((((((0 + i0))) * (2)) + ((v71) * (32))) + ((v90) // (4))) // (16)) * (16))) + ((((((((0 + i0))) * (8)) + ((v71) * (128))) + (v90)) // (64)) * (16))) // (32)) * (-128))) + ((((((((((((0 + i0))) * (8)) + ((v71) * (128))) + (v90)) // (64)) // (16)) * (-8)) + ((v44) * (8))) + (((((((((0 + i0))) * (2)) + ((v71) * (32))) + ((v90) // (4))) - ((((((((0 + i0))) * (2)) + ((v71) * (32))) + ((v90) // (4))) // (16)) * (16))) + ((((((((0 + i0))) * (8)) + ((v71) * (128))) + (v90)) // (64)) * (16))) // (32))) * (v108)))])))
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v91[i0, i1, i2, i3] = v91[i0, i1, i2, i3]
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v92[i0, i1, i2, i3] = v92[i0, i1, i2, i3]
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v93[i0, i1, i2, i3] = v93[i0, i1, i2, i3]
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v94[i0, i1, i2, i3] = v94[i0, i1, i2, i3]
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v95[i0, i1, i2, i3] = v95[i0, i1, i2, i3]
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v96[i0, i1, i2, i3] = v96[i0, i1, i2, i3]
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v97[i0, i1, i2, i3] = v97[i0, i1, i2, i3]
                        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                            v98[i0, i1, i2, i3] = v98[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v81[i0, i1, i2, i3] = v91[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v82[i0, i1, i2, i3] = v92[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v83[i0, i1, i2, i3] = v93[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v84[i0, i1, i2, i3] = v94[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v85[i0, i1, i2, i3] = v95[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v86[i0, i1, i2, i3] = v96[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v87[i0, i1, i2, i3] = v97[i0, i1, i2, i3]
                    for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                        v88[i0, i1, i2, i3] = v98[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v72[i0, i1, i2, i3] = v81[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v73[i0, i1, i2, i3] = v82[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v74[i0, i1, i2, i3] = v83[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v75[i0, i1, i2, i3] = v84[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v76[i0, i1, i2, i3] = v85[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v77[i0, i1, i2, i3] = v86[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v78[i0, i1, i2, i3] = v87[i0, i1, i2, i3]
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v79[i0, i1, i2, i3] = v88[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v45[i0, i1, i2, i3] = v72[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v46[i0, i1, i2, i3] = v73[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v47[i0, i1, i2, i3] = v74[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v48[i0, i1, i2, i3] = v75[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v49[i0, i1, i2, i3] = v76[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v50[i0, i1, i2, i3] = v77[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v51[i0, i1, i2, i3] = v78[i0, i1, i2, i3]
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v52[i0, i1, i2, i3] = v79[i0, i1, i2, i3]
        for v115 in T.serial(0, 8):
            v116 = T.cast(v115, T.int32)
            # v118 = ptr(v38, _59)
            # v120 = ptr(v38, _62)
            v121 = v115 * v20
            # v122 = ptr(v38, v121)
            for v123 in T.serial(0, 8, 4):
                v124 = T.cast(v123, T.int32)
                # v127 = ptr(arg2, _75)
                v128 = v123 * v23
                v129 = T.cast(v128, T.int64)
                v130 = v129 // v16
                # v131 = ptr(v38, v130)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (8))) + (v116)) * (arg4)) + (((v37) + ((T.cast((((0 + i0))), T.int32)) * (8))) + (v124))), T.int32)) * (4)), T.int64)) // (4))] = (v38[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v121) + v130)])
                # v132 = ptr(v38, v13)
                # v133 = ptr(arg2, v13)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (8))) + (v116)) * (arg4)) + (((v37) + ((T.cast((((0 + i0))), T.int32)) * (8))) + (v124))), T.int32)) * (4)), T.int64)) // (4)) + v13)] = (v38[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v121) + v130) + v13)])
                # v134 = ptr(v38, v14)
                # v135 = ptr(arg2, v14)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (8))) + (v116)) * (arg4)) + (((v37) + ((T.cast((((0 + i0))), T.int32)) * (8))) + (v124))), T.int32)) * (4)), T.int64)) // (4)) + v14)] = (v38[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v121) + v130) + v14)])
                # v136 = ptr(v38, v15)
                # v137 = ptr(arg2, v15)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (8))) + (v116)) * (arg4)) + (((v37) + ((T.cast((((0 + i0))), T.int32)) * (8))) + (v124))), T.int32)) * (4)), T.int64)) // (4)) + v15)] = (v38[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v121) + v130) + v15)])

_compiled_launch_sgemm_t_8x8_sliced_k_f32x4 = None
def run(*args):
    global _compiled_launch_sgemm_t_8x8_sliced_k_f32x4
    if _compiled_launch_sgemm_t_8x8_sliced_k_f32x4 is None:
        _compiled_launch_sgemm_t_8x8_sliced_k_f32x4 = tilelang.compile(launch_sgemm_t_8x8_sliced_k_f32x4, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x8_sliced_k_f32x4(*args)

