import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 127
    v1 = 128
    v2 = arg4 + v0
    v3 = T.truncdiv(v2, v1)
    v4 = arg3 + v0
    v5 = T.truncdiv(v4, v1)
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 4
        v9 = 2048
        v10 = 0
        v11 = 3
        v12 = 2
        v13 = 4
        v14 = 128
        v15 = 8
        v16 = 64
        v17 = 1024
        v18 = 128
        v19 = 1
        v20 = -1
        v21 = 15
        v22 = 64
        v23 = 4
        v24 = 16
        v25 = 2
        v26 = 1
        v27 = 0.0
        v28 = 8
        v29 = 0
        v30 = block_x
        v31 = block_y
        v32 = arg5 + v21
        v33 = T.truncdiv(v32, v24)
        v34 = T.cast(v33, T.int32)
        v35 = T.alloc_shared((4096,), T.float32)
        v36 = T.alloc_shared((4096,), T.float32)
        v37 = v31 * v18
        v38 = v30 * v18
        # v39 = ptr(v36, v10)
        # v40 = ptr(v35, v9)
        # v41 = ptr(v36, v9)
        v42 = v37 + v22
        v43 = T.alloc_shared((16384,), T.float32)
        v44 = T.alloc_shared((2048,), T.float32)
        v45 = T.alloc_shared((2048,), T.float32)
        v46 = T.alloc_shared((2048,), T.float32)
        # v51 = ptr(v43, _53)
        for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
            v43[(((((((((((0 + i0))))))) * (1024)) + ((((((((0 + i1))))))) * (64))) + ((((((0 + i2))))))) + ((((((0 + i3))))) * (8)))] = (0.0)
        # v57 = ptr(v36, _79)
        # v58 = ptr(v46, _81)
        # v60 = ptr(v46, _84)
        for v61 in T.serial(0, 8, 4):
            v62 = T.cast(v61, T.int32)
            # v65 = ptr(v36, _158)
            # v66 = ptr(arg1, _164)
            for i0, i1 in T.Parallel(16, 16):
                v36[((v10 + ((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))), T.int32)) * (128))) + (T.truncdiv((T.cast(((T.cast((((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)) + (v62)), T.int32)) * (4)), T.int64)), (4))))] = (arg1[(T.truncdiv((T.cast(((T.cast(((((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (arg4)) + ((v38) + ((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)))) + (v62)), T.int32)) * (4)), T.int64)), (4)))])
            # v67 = ptr(arg1, v19)
            # v68 = ptr(v36, v19)
            for i0, i1 in T.Parallel(16, 16):
                v36[(((v10 + ((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))), T.int32)) * (128))) + (T.truncdiv((T.cast(((T.cast((((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)) + (v62)), T.int32)) * (4)), T.int64)), (4)))) + v19)] = (arg1[((T.truncdiv((T.cast(((T.cast(((((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (arg4)) + ((v38) + ((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)))) + (v62)), T.int32)) * (4)), T.int64)), (4))) + v19)])
            # v69 = ptr(arg1, v12)
            # v70 = ptr(v36, v12)
            for i0, i1 in T.Parallel(16, 16):
                v36[(((v10 + ((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))), T.int32)) * (128))) + (T.truncdiv((T.cast(((T.cast((((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)) + (v62)), T.int32)) * (4)), T.int64)), (4)))) + v12)] = (arg1[((T.truncdiv((T.cast(((T.cast(((((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (arg4)) + ((v38) + ((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)))) + (v62)), T.int32)) * (4)), T.int64)), (4))) + v12)])
            # v71 = ptr(arg1, v11)
            # v72 = ptr(v36, v11)
            for i0, i1 in T.Parallel(16, 16):
                v36[(((v10 + ((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))), T.int32)) * (128))) + (T.truncdiv((T.cast(((T.cast((((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)) + (v62)), T.int32)) * (4)), T.int64)), (4)))) + v11)] = (arg1[((T.truncdiv((T.cast(((T.cast(((((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (arg4)) + ((v38) + ((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)))) + (v62)), T.int32)) * (4)), T.int64)), (4))) + v11)])
            v73 = v61 * v8
            v74 = T.cast(v73, T.int64)
            v75 = T.truncdiv(v74, v13)
            # v76 = ptr(v46, v75)
            # v77 = ptr(arg0, _184)
            for i0, i1 in T.Parallel(16, 16):
                v46[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v75)] = (arg0[(T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2)))) * (arg5)) + (T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8)))) + (v62)), T.int32)) * (4)), T.int64)), (4)))])
            # v78 = ptr(arg0, v19)
            # v79 = ptr(v46, v19)
            for i0, i1 in T.Parallel(16, 16):
                v46[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v75) + v19)] = (arg0[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2)))) * (arg5)) + (T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8)))) + (v62)), T.int32)) * (4)), T.int64)), (4))) + v19)])
            # v80 = ptr(arg0, v12)
            # v81 = ptr(v46, v12)
            for i0, i1 in T.Parallel(16, 16):
                v46[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v75) + v12)] = (arg0[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2)))) * (arg5)) + (T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8)))) + (v62)), T.int32)) * (4)), T.int64)), (4))) + v12)])
            # v82 = ptr(arg0, v11)
            # v83 = ptr(v46, v11)
            for i0, i1 in T.Parallel(16, 16):
                v46[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v75) + v11)] = (arg0[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2)))) * (arg5)) + (T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8)))) + (v62)), T.int32)) * (4)), T.int64)), (4))) + v11)])
        # v85 = ptr(v35, _98)
        # v86 = ptr(v46, _105)
        for i0, i1, i2 in T.Parallel(16, 16, 8):
            v35[((((((((0 + i2)))) + (((T.cast((T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8))), T.int32))))) * (((128)))) + (((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))), T.int32))))) + (0))] = (v46[((((((((0 + i0))) * (128)))) + ((((((0 + i1))) * (8))))) + ((((0 + i2)))))])
        for v87 in T.serial(1, v34):
            # v88 = ptr(v44, _81)
            # v89 = ptr(v44, _84)
            # v90 = ptr(v44, v8)
            # v91 = ptr(v44, v11)
            # v92 = ptr(v44, v12)
            # v93 = ptr(v44, v19)
            # v94 = ptr(v44, v11)
            # v95 = ptr(v44, v12)
            # v96 = ptr(v44, v19)
            # v97 = ptr(v45, _81)
            # v98 = ptr(v45, _84)
            # v99 = ptr(v45, v8)
            # v100 = ptr(v45, v11)
            # v101 = ptr(v45, v12)
            # v102 = ptr(v45, v19)
            # v103 = ptr(v45, v11)
            # v104 = ptr(v45, v12)
            # v105 = ptr(v45, v19)
            v108 = T.cast(v87, T.int32)
            v109 = v108 + v20
            v110 = v109 & v26
            v111 = v108 & v26
            v112 = v108 * v24
            v113 = T.cast(v111, T.int32)
            v114 = v113 * v9
            # v115 = ptr(v36, v114)
            # v116 = ptr(v36, _79)
            for v117 in T.serial(0, 8, 4):
                v118 = T.cast(v117, T.int32)
                # v120 = ptr(v36, _225)
                # v121 = ptr(arg1, _231)
                for i0, i1 in T.Parallel(16, 16):
                    v36[((v114 + ((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))), T.int32)) * (128))) + (T.truncdiv((T.cast(((T.cast((((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)) + (v118)), T.int32)) * (4)), T.int64)), (4))))] = (arg1[(T.truncdiv((T.cast(((T.cast((((((v112) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16)))) * (arg4)) + ((v38) + ((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)))) + (v118)), T.int32)) * (4)), T.int64)), (4)))])
                # v122 = ptr(arg1, v19)
                # v123 = ptr(v36, v19)
                for i0, i1 in T.Parallel(16, 16):
                    v36[(((v114 + ((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))), T.int32)) * (128))) + (T.truncdiv((T.cast(((T.cast((((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)) + (v118)), T.int32)) * (4)), T.int64)), (4)))) + v19)] = (arg1[((T.truncdiv((T.cast(((T.cast((((((v112) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16)))) * (arg4)) + ((v38) + ((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)))) + (v118)), T.int32)) * (4)), T.int64)), (4))) + v19)])
                # v124 = ptr(arg1, v12)
                # v125 = ptr(v36, v12)
                for i0, i1 in T.Parallel(16, 16):
                    v36[(((v114 + ((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))), T.int32)) * (128))) + (T.truncdiv((T.cast(((T.cast((((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)) + (v118)), T.int32)) * (4)), T.int64)), (4)))) + v12)] = (arg1[((T.truncdiv((T.cast(((T.cast((((((v112) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16)))) * (arg4)) + ((v38) + ((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)))) + (v118)), T.int32)) * (4)), T.int64)), (4))) + v12)])
                # v126 = ptr(arg1, v11)
                # v127 = ptr(v36, v11)
                for i0, i1 in T.Parallel(16, 16):
                    v36[(((v114 + ((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))), T.int32)) * (128))) + (T.truncdiv((T.cast(((T.cast((((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)) + (v118)), T.int32)) * (4)), T.int64)), (4)))) + v11)] = (arg1[((T.truncdiv((T.cast(((T.cast((((((v112) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16)))) * (arg4)) + ((v38) + ((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (16))) * (8)))) + (v118)), T.int32)) * (4)), T.int64)), (4))) + v11)])
                v128 = v117 * v8
                v129 = T.cast(v128, T.int64)
                v130 = T.truncdiv(v129, v13)
                # v131 = ptr(v46, v130)
                # v132 = ptr(arg0, _251)
                for i0, i1 in T.Parallel(16, 16):
                    v46[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v130)] = (arg0[(T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2)))) * (arg5)) + ((v112) + (T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8))))) + (v118)), T.int32)) * (4)), T.int64)), (4)))])
                # v133 = ptr(arg0, v19)
                # v134 = ptr(v46, v19)
                for i0, i1 in T.Parallel(16, 16):
                    v46[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v130) + v19)] = (arg0[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2)))) * (arg5)) + ((v112) + (T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8))))) + (v118)), T.int32)) * (4)), T.int64)), (4))) + v19)])
                # v135 = ptr(arg0, v12)
                # v136 = ptr(v46, v12)
                for i0, i1 in T.Parallel(16, 16):
                    v46[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v130) + v12)] = (arg0[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2)))) * (arg5)) + ((v112) + (T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8))))) + (v118)), T.int32)) * (4)), T.int64)), (4))) + v12)])
                # v137 = ptr(arg0, v11)
                # v138 = ptr(v46, v11)
                for i0, i1 in T.Parallel(16, 16):
                    v46[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v130) + v11)] = (arg0[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2)))) * (arg5)) + ((v112) + (T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8))))) + (v118)), T.int32)) * (4)), T.int64)), (4))) + v11)])
            v139 = T.cast(v110, T.int32)
            v140 = v139 * v9
            # v141 = ptr(v35, v140)
            # v142 = ptr(v36, v140)
            for v143 in T.serial(0, 16):
                v144 = v143 * v14
                # v145 = ptr(v35, v144)
                # v147 = ptr(v35, _221)
                for i0, i1 in T.Parallel(16, 16):
                    v45[(((((0 + i0))) * (128)) + ((((0 + i1))) * (8)))] = (v35[((v140 + v144) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4))))])
                # v148 = ptr(v35, v19)
                for i0, i1 in T.Parallel(16, 16):
                    v45[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v19)] = (v35[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v19)])
                # v149 = ptr(v35, v12)
                for i0, i1 in T.Parallel(16, 16):
                    v45[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v12)] = (v35[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v12)])
                # v150 = ptr(v35, v11)
                for i0, i1 in T.Parallel(16, 16):
                    v45[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v11)] = (v35[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v11)])
                # v151 = ptr(v35, _230)
                for i0, i1 in T.Parallel(16, 16):
                    v45[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8)] = (v35[((v140 + v144) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4))))])
                # v152 = ptr(v35, v19)
                for i0, i1 in T.Parallel(16, 16):
                    v45[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v19)] = (v35[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v19)])
                # v153 = ptr(v35, v12)
                for i0, i1 in T.Parallel(16, 16):
                    v45[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v12)] = (v35[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v12)])
                # v154 = ptr(v35, v11)
                for i0, i1 in T.Parallel(16, 16):
                    v45[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v11)] = (v35[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v11)])
                # v155 = ptr(v36, v144)
                # v156 = ptr(v36, _240)
                for i0, i1 in T.Parallel(16, 16):
                    v44[(((((0 + i0))) * (128)) + ((((0 + i1))) * (8)))] = (v36[((v140 + v144) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4))))])
                # v157 = ptr(v36, v19)
                for i0, i1 in T.Parallel(16, 16):
                    v44[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v19)] = (v36[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v19)])
                # v158 = ptr(v36, v12)
                for i0, i1 in T.Parallel(16, 16):
                    v44[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v12)] = (v36[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v12)])
                # v159 = ptr(v36, v11)
                for i0, i1 in T.Parallel(16, 16):
                    v44[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v11)] = (v36[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v11)])
                # v160 = ptr(v36, _249)
                for i0, i1 in T.Parallel(16, 16):
                    v44[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8)] = (v36[((v140 + v144) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4))))])
                # v161 = ptr(v36, v19)
                for i0, i1 in T.Parallel(16, 16):
                    v44[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v19)] = (v36[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v19)])
                # v162 = ptr(v36, v12)
                for i0, i1 in T.Parallel(16, 16):
                    v44[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v12)] = (v36[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v12)])
                # v163 = ptr(v36, v11)
                for i0, i1 in T.Parallel(16, 16):
                    v44[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v11)] = (v36[(((v140 + v144) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v11)])
                # v166 = ptr(v45, _272)
                v167 = T.alloc_fragment((16, 16, 8, 1), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 1):
                    v167[i0, i1, i2, i3] = v45[((((((((0 + i0))))) * (128)) + ((((((0 + i1))))) * (8))) + (((((0 + i2))))))]
                # v170 = ptr(v44, _284)
                v171 = T.alloc_fragment((16, 16, 1, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 1, 8):
                    v171[i0, i1, i2, i3] = v44[((((((((0 + i0))))) * (128)) + ((((((0 + i1))))) * (8))) + (((((0 + i3))))))]
                # v172 = ptr(v43, _296)
                v173 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v173[i0, i1, i2, i3] = v43[(((((((((0 + i0))))) * (1024)) + ((((((0 + i1))))) * (64))) + ((((((0 + i2))))) * (8))) + (((((0 + i3))))))]
                v174 = T.alloc_fragment((16, 16, 8, 8), T.float32)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v174[i0, i1, i2, i3] = v173[i0, i1, i2, i3]
                for i0 in T.serial(0, 16):
                    for i1 in T.serial(0, 16):
                        T.gemm(T.Buffer((8, 1), T.float32, v167.data, elem_offset=(((i0 * 16) + i1) * 8), scope="local.fragment"), T.Buffer((1, 8), T.float32, v171.data, elem_offset=(((i0 * 16) + i1) * 8), scope="local.fragment"), T.Buffer((8, 8), T.float32, v174.data, elem_offset=((((i0 * 16) + i1) * 8) * 8), scope="local.fragment"), clear_accum=False)
                for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                    v43[(((((((((0 + i0))))) * (1024)) + ((((((0 + i1))))) * (64))) + ((((((0 + i2))))) * (8))) + (((((0 + i3))))))] = v174[i0, i1, i2, i3]
            # v175 = ptr(v35, _215)
            for i0, i1, i2 in T.Parallel(16, 16, 8):
                v35[((((T.cast(((((T.if_then_else(((T.truncmod((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))) == (0)), (0), (8))))) + (T.cast(((((0 + i2)))), T.int32))), T.int32)) * (((128)))) + (((T.cast((T.truncdiv((((T.cast((((0 + i1))), T.int32)) * (16)) + (T.cast((((0 + i0))), T.int32))), (2))), T.int32))))) + (v114))] = (v46[((((((((0 + i0))) * (128)))) + ((((((0 + i1))) * (8))))) + ((((0 + i2)))))])
        # v178 = ptr(v45, _81)
        # v179 = ptr(v45, _84)
        # v180 = ptr(v45, v19)
        # v181 = ptr(v45, v12)
        # v182 = ptr(v45, v11)
        # v183 = ptr(v45, v8)
        # v184 = ptr(v45, v19)
        # v185 = ptr(v45, v12)
        # v186 = ptr(v45, v11)
        # v187 = ptr(v44, _81)
        # v188 = ptr(v44, _84)
        # v189 = ptr(v44, v19)
        # v190 = ptr(v44, v12)
        # v191 = ptr(v44, v11)
        # v192 = ptr(v44, v8)
        # v193 = ptr(v44, v19)
        # v194 = ptr(v44, v12)
        # v195 = ptr(v44, v11)
        for v196 in T.serial(0, 16):
            v197 = v196 * v14
            # v198 = ptr(v35, v197)
            # v200 = ptr(v35, _153)
            for i0, i1 in T.Parallel(16, 16):
                v45[(((((0 + i0))) * (128)) + ((((0 + i1))) * (8)))] = (v35[((v9 + v197) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4))))])
            # v201 = ptr(v35, v19)
            for i0, i1 in T.Parallel(16, 16):
                v45[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v19)] = (v35[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v19)])
            # v202 = ptr(v35, v12)
            for i0, i1 in T.Parallel(16, 16):
                v45[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v12)] = (v35[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v12)])
            # v203 = ptr(v35, v11)
            for i0, i1 in T.Parallel(16, 16):
                v45[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v11)] = (v35[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v11)])
            # v204 = ptr(v35, _162)
            for i0, i1 in T.Parallel(16, 16):
                v45[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8)] = (v35[((v9 + v197) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4))))])
            # v205 = ptr(v35, v19)
            for i0, i1 in T.Parallel(16, 16):
                v45[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v19)] = (v35[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v19)])
            # v206 = ptr(v35, v12)
            for i0, i1 in T.Parallel(16, 16):
                v45[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v12)] = (v35[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v12)])
            # v207 = ptr(v35, v11)
            for i0, i1 in T.Parallel(16, 16):
                v45[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v11)] = (v35[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v11)])
            # v208 = ptr(v36, v197)
            # v209 = ptr(v36, _172)
            for i0, i1 in T.Parallel(16, 16):
                v44[(((((0 + i0))) * (128)) + ((((0 + i1))) * (8)))] = (v36[((v9 + v197) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4))))])
            # v210 = ptr(v36, v19)
            for i0, i1 in T.Parallel(16, 16):
                v44[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v19)] = (v36[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v19)])
            # v211 = ptr(v36, v12)
            for i0, i1 in T.Parallel(16, 16):
                v44[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v12)] = (v36[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v12)])
            # v212 = ptr(v36, v11)
            for i0, i1 in T.Parallel(16, 16):
                v44[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v11)] = (v36[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))), T.int32)) * (4)), T.int64)), (4)))) + v11)])
            # v213 = ptr(v36, _181)
            for i0, i1 in T.Parallel(16, 16):
                v44[((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8)] = (v36[((v9 + v197) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4))))])
            # v214 = ptr(v36, v19)
            for i0, i1 in T.Parallel(16, 16):
                v44[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v19)] = (v36[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v19)])
            # v215 = ptr(v36, v12)
            for i0, i1 in T.Parallel(16, 16):
                v44[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v12)] = (v36[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v12)])
            # v216 = ptr(v36, v11)
            for i0, i1 in T.Parallel(16, 16):
                v44[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (8))) + v8) + v11)] = (v36[(((v9 + v197) + (T.truncdiv((T.cast(((T.cast(((T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))) + (64)), T.int32)) * (4)), T.int64)), (4)))) + v11)])
            # v219 = ptr(v45, _204)
            v220 = T.alloc_fragment((16, 16, 8, 1), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 1):
                v220[i0, i1, i2, i3] = v45[((((((((0 + i0))))) * (128)) + ((((((0 + i1))))) * (8))) + (((((0 + i2))))))]
            # v223 = ptr(v44, _216)
            v224 = T.alloc_fragment((16, 16, 1, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 1, 8):
                v224[i0, i1, i2, i3] = v44[((((((((0 + i0))))) * (128)) + ((((((0 + i1))))) * (8))) + (((((0 + i3))))))]
            # v225 = ptr(v43, _228)
            v226 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v226[i0, i1, i2, i3] = v43[(((((((((0 + i0))))) * (1024)) + ((((((0 + i1))))) * (64))) + ((((((0 + i2))))) * (8))) + (((((0 + i3))))))]
            v227 = T.alloc_fragment((16, 16, 8, 8), T.float32)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v227[i0, i1, i2, i3] = v226[i0, i1, i2, i3]
            for i0 in T.serial(0, 16):
                for i1 in T.serial(0, 16):
                    T.gemm(T.Buffer((8, 1), T.float32, v220.data, elem_offset=(((i0 * 16) + i1) * 8), scope="local.fragment"), T.Buffer((1, 8), T.float32, v224.data, elem_offset=(((i0 * 16) + i1) * 8), scope="local.fragment"), T.Buffer((8, 8), T.float32, v227.data, elem_offset=((((i0 * 16) + i1) * 8) * 8), scope="local.fragment"), clear_accum=False)
            for i0, i1, i2, i3 in T.Parallel(16, 16, 8, 8):
                v43[(((((((((0 + i0))))) * (1024)) + ((((((0 + i1))))) * (64))) + ((((((0 + i2))))) * (8))) + (((((0 + i3))))))] = v227[i0, i1, i2, i3]
        for v228 in T.serial(0, 4):
            v229 = T.cast(v228, T.int32)
            # v231 = ptr(arg2, _159)
            # v233 = ptr(v43, _162)
            # v235 = ptr(v43, _165)
            v236 = v228 * v15
            # v237 = ptr(v43, v236)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v229)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))), T.int32)) * (4)), T.int64)), (4)))] = (v43[((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v236)])
            # v238 = ptr(v43, v19)
            # v239 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v229)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))), T.int32)) * (4)), T.int64)), (4))) + v19)] = (v43[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v236) + v19)])
            # v240 = ptr(v43, v12)
            # v241 = ptr(arg2, v12)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v229)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))), T.int32)) * (4)), T.int64)), (4))) + v12)] = (v43[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v236) + v12)])
            # v242 = ptr(v43, v11)
            # v243 = ptr(arg2, v11)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast((((((v37) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v229)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))), T.int32)) * (4)), T.int64)), (4))) + v11)] = (v43[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v236) + v11)])
            # v244 = ptr(arg2, _183)
            # v245 = ptr(v43, v8)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(T.truncdiv((T.cast(((T.cast(((((((v37) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v229)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))) + (64)), T.int32)) * (4)), T.int64)), (4)))] = (v43[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v236) + v8)])
            # v246 = ptr(v43, v19)
            # v247 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast(((((((v37) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v229)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))) + (64)), T.int32)) * (4)), T.int64)), (4))) + v19)] = (v43[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v236) + v8) + v19)])
            # v248 = ptr(v43, v12)
            # v249 = ptr(arg2, v12)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast(((((((v37) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v229)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))) + (64)), T.int32)) * (4)), T.int64)), (4))) + v12)] = (v43[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v236) + v8) + v12)])
            # v250 = ptr(v43, v11)
            # v251 = ptr(arg2, v11)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast(((((((v37) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v229)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))) + (64)), T.int32)) * (4)), T.int64)), (4))) + v11)] = (v43[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v236) + v8) + v11)])
        for v252 in T.serial(0, 4):
            v253 = T.cast(v252, T.int32)
            # v255 = ptr(arg2, _159)
            v256 = v253 + v23
            v257 = T.cast(v256, T.int32)
            # v259 = ptr(v43, _164)
            # v261 = ptr(v43, _167)
            v262 = v257 * v15
            # v263 = ptr(v43, v262)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(T.truncdiv((T.cast(((T.cast((((((v42) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v253)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))), T.int32)) * (4)), T.int64)), (4)))] = (v43[((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v262)])
            # v264 = ptr(v43, v19)
            # v265 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast((((((v42) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v253)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))), T.int32)) * (4)), T.int64)), (4))) + v19)] = (v43[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v262) + v19)])
            # v266 = ptr(v43, v12)
            # v267 = ptr(arg2, v12)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast((((((v42) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v253)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))), T.int32)) * (4)), T.int64)), (4))) + v12)] = (v43[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v262) + v12)])
            # v268 = ptr(v43, v11)
            # v269 = ptr(arg2, v11)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast((((((v42) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v253)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))), T.int32)) * (4)), T.int64)), (4))) + v11)] = (v43[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v262) + v11)])
            # v270 = ptr(arg2, _185)
            # v271 = ptr(v43, v8)
            for i0, i1 in T.Parallel(16, 16):
                arg2[(T.truncdiv((T.cast(((T.cast(((((((v42) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v253)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))) + (64)), T.int32)) * (4)), T.int64)), (4)))] = (v43[(((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v262) + v8)])
            # v272 = ptr(v43, v19)
            # v273 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast(((((((v42) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v253)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))) + (64)), T.int32)) * (4)), T.int64)), (4))) + v19)] = (v43[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v262) + v8) + v19)])
            # v274 = ptr(v43, v12)
            # v275 = ptr(arg2, v12)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast(((((((v42) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v253)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))) + (64)), T.int32)) * (4)), T.int64)), (4))) + v12)] = (v43[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v262) + v8) + v12)])
            # v276 = ptr(v43, v11)
            # v277 = ptr(arg2, v11)
            for i0, i1 in T.Parallel(16, 16):
                arg2[((T.truncdiv((T.cast(((T.cast(((((((v42) + (T.truncdiv(((T.cast((((0 + i1))), T.int32)) * (8)), (2)))) + (v253)) * (arg4)) + ((v38) + (T.truncdiv(((T.cast((((0 + i0))), T.int32)) * (8)), (2))))) + (64)), T.int32)) * (4)), T.int64)), (4))) + v11)] = (v43[((((((((0 + i0))) * (1024)) + ((((0 + i1))) * (64))) + v262) + v8) + v11)])

_compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf = None
def run(*args):
    global _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf
    if _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf is None:
        _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf = tilelang.compile(launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf(*args)
