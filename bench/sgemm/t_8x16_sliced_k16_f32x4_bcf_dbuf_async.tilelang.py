import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 127
    v1 = 255
    v2 = 256
    v3 = 128
    v4 = arg4 + v1
    v5 = v4 // v2
    v6 = arg3 + v0
    v7 = v6 // v3
    v8 = T.cast(v5, T.int32)
    v9 = T.cast(v7, T.int32)
    with T.Kernel(v8, v9, threads=128) as (block_x, block_y):
        v10 = 4096
        v11 = 2048
        v12 = 0
        v13 = 8
        v14 = 3
        v15 = 2
        v16 = 4
        v17 = 256
        v18 = 128
        v19 = 16
        v20 = 128
        v21 = 256
        v22 = 1
        v23 = 4
        v24 = -1
        v25 = 15
        v26 = 2
        v27 = 1
        v28 = 0.0
        v29 = 16
        v30 = 8
        v31 = 0
        v32 = block_x
        v33 = block_y
        v34 = arg5 + v25
        v35 = v34 // v29
        v36 = T.cast(v35, T.int32)
        v37 = T.alloc_shared((4096,), T.float32)
        v38 = T.alloc_shared((8192,), T.float32)
        v39 = v33 * v20
        v40 = v32 * v21
        # v41 = ptr(v38, v12)
        # v42 = ptr(v37, v11)
        # v43 = ptr(v38, v10)
        v44 = T.alloc_shared((32768,), T.float32)
        v45 = T.alloc_shared((4096,), T.float32)
        v46 = T.alloc_shared((2048,), T.float32)
        v47 = T.alloc_shared((2048,), T.float32)
        for v48 in T.serial(0, 8):
            for v49 in T.serial(0, 16):
                v50 = v48 * v19
                v51 = v50 + v49
                # v52 = ptr(v44, _101)
                for i0, i1 in T.Parallel(16, 16):
                    v44[(((((0 + i0))) * (v11)) + (((((0 + i1))) * (v18)) + (v51)))] = (v28)
        # v53 = ptr(v38, _49)
        for v54 in T.serial(0, 16, 4):
            v55 = T.cast(v54, T.int32)
            # v56 = ptr(v38, _101)
            # v57 = ptr(arg1, _107)
            for i0, i1 in T.Parallel(16, 16):
                v38[((v12 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)), T.int32)) * (v17))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)) + (v55)), T.int32)) * (v23)), T.int64)) // (v16)))] = (arg1[((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)) * (arg4)) + ((v40) + (((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)))) + (v55)), T.int32)) * (v23)), T.int64)) // (v16))])
            # v58 = ptr(arg1, v22)
            # v59 = ptr(v38, v22)
            for i0, i1 in T.Parallel(16, 16):
                v38[(((v12 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)), T.int32)) * (v17))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)) + (v55)), T.int32)) * (v23)), T.int64)) // (v16))) + v22)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)) * (arg4)) + ((v40) + (((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)))) + (v55)), T.int32)) * (v23)), T.int64)) // (v16)) + v22)])
            # v60 = ptr(arg1, v15)
            # v61 = ptr(v38, v15)
            for i0, i1 in T.Parallel(16, 16):
                v38[(((v12 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)), T.int32)) * (v17))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)) + (v55)), T.int32)) * (v23)), T.int64)) // (v16))) + v15)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)) * (arg4)) + ((v40) + (((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)))) + (v55)), T.int32)) * (v23)), T.int64)) // (v16)) + v15)])
            # v62 = ptr(arg1, v14)
            # v63 = ptr(v38, v14)
            for i0, i1 in T.Parallel(16, 16):
                v38[(((v12 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)), T.int32)) * (v17))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)) + (v55)), T.int32)) * (v23)), T.int64)) // (v16))) + v14)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)) * (arg4)) + ((v40) + (((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)))) + (v55)), T.int32)) * (v23)), T.int64)) // (v16)) + v14)])
        # v64 = ptr(v47, _52)
        # v65 = ptr(v47, _55)
        for v66 in T.serial(0, 8, 4):
            v67 = T.cast(v66, T.int32)
            v68 = v66 * v23
            v69 = T.cast(v68, T.int64)
            v70 = v69 // v16
            # v71 = ptr(v47, v70)
            # v72 = ptr(arg0, _105)
            for i0, i1 in T.Parallel(16, 16):
                v47[((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v70)] = (arg0[((T.cast(((T.cast((((((v39) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30)))) + (v67)), T.int32)) * (v23)), T.int64)) // (v16))])
            # v73 = ptr(arg0, v22)
            # v74 = ptr(v47, v22)
            for i0, i1 in T.Parallel(16, 16):
                v47[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v70) + v22)] = (arg0[(((T.cast(((T.cast((((((v39) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30)))) + (v67)), T.int32)) * (v23)), T.int64)) // (v16)) + v22)])
            # v75 = ptr(arg0, v15)
            # v76 = ptr(v47, v15)
            for i0, i1 in T.Parallel(16, 16):
                v47[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v70) + v15)] = (arg0[(((T.cast(((T.cast((((((v39) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30)))) + (v67)), T.int32)) * (v23)), T.int64)) // (v16)) + v15)])
            # v77 = ptr(arg0, v14)
            # v78 = ptr(v47, v14)
            for i0, i1 in T.Parallel(16, 16):
                v47[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v70) + v14)] = (arg0[(((T.cast(((T.cast((((((v39) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30)))) + (v67)), T.int32)) * (v23)), T.int64)) // (v16)) + v14)])
        # v79 = ptr(v37, _72)
        # v80 = ptr(v47, _79)
        for i0, i1, i2 in T.Parallel(16, 16, 8):
            v37[((v12) + (((((((0 + i2)))) + (((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30))), T.int32))))) * (((v18)))) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26)), T.int32))))))] = (v47[(((((((0 + i0))) * (v18)))) + (((((((0 + i1))) * (v13)))) + ((((0 + i2))))))])
        for v81 in T.serial(1, v36):
            # v82 = ptr(v45, _94)
            # v83 = ptr(v45, _97)
            # v84 = ptr(v46, _52)
            # v85 = ptr(v46, _55)
            v86 = T.cast(v81, T.int32)
            v87 = v86 + v24
            v88 = v87 & v27
            v89 = v86 & v27
            v90 = v86 * v29
            v91 = T.cast(v89, T.int32)
            v92 = v91 * v10
            # v93 = ptr(v38, v92)
            # v94 = ptr(v38, _49)
            for v95 in T.serial(0, 16, 4):
                v96 = T.cast(v95, T.int32)
                # v97 = ptr(v38, _130)
                # v98 = ptr(arg1, _136)
                for i0, i1 in T.Parallel(16, 16):
                    v38[((v92 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)), T.int32)) * (v17))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)) + (v96)), T.int32)) * (v23)), T.int64)) // (v16)))] = (arg1[((T.cast(((T.cast((((((v90) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29))) * (arg4)) + ((v40) + (((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)))) + (v96)), T.int32)) * (v23)), T.int64)) // (v16))])
                # v99 = ptr(arg1, v22)
                # v100 = ptr(v38, v22)
                for i0, i1 in T.Parallel(16, 16):
                    v38[(((v92 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)), T.int32)) * (v17))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)) + (v96)), T.int32)) * (v23)), T.int64)) // (v16))) + v22)] = (arg1[(((T.cast(((T.cast((((((v90) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29))) * (arg4)) + ((v40) + (((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)))) + (v96)), T.int32)) * (v23)), T.int64)) // (v16)) + v22)])
                # v101 = ptr(arg1, v15)
                # v102 = ptr(v38, v15)
                for i0, i1 in T.Parallel(16, 16):
                    v38[(((v92 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)), T.int32)) * (v17))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)) + (v96)), T.int32)) * (v23)), T.int64)) // (v16))) + v15)] = (arg1[(((T.cast(((T.cast((((((v90) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29))) * (arg4)) + ((v40) + (((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)))) + (v96)), T.int32)) * (v23)), T.int64)) // (v16)) + v15)])
                # v103 = ptr(arg1, v14)
                # v104 = ptr(v38, v14)
                for i0, i1 in T.Parallel(16, 16):
                    v38[(((v92 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29)), T.int32)) * (v17))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)) + (v96)), T.int32)) * (v23)), T.int64)) // (v16))) + v14)] = (arg1[(((T.cast(((T.cast((((((v90) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v29))) * (arg4)) + ((v40) + (((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v29)) * (v29)))) + (v96)), T.int32)) * (v23)), T.int64)) // (v16)) + v14)])
            for v105 in T.serial(0, 8, 4):
                v106 = T.cast(v105, T.int32)
                v107 = v105 * v23
                v108 = T.cast(v107, T.int64)
                v109 = v108 // v16
                # v110 = ptr(v47, v109)
                # v111 = ptr(arg0, _134)
                for i0, i1 in T.Parallel(16, 16):
                    v47[((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v109)] = (arg0[((T.cast(((T.cast((((((v39) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26))) * (arg5)) + ((v90) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30))))) + (v106)), T.int32)) * (v23)), T.int64)) // (v16))])
                # v112 = ptr(arg0, v22)
                # v113 = ptr(v47, v22)
                for i0, i1 in T.Parallel(16, 16):
                    v47[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v109) + v22)] = (arg0[(((T.cast(((T.cast((((((v39) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26))) * (arg5)) + ((v90) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30))))) + (v106)), T.int32)) * (v23)), T.int64)) // (v16)) + v22)])
                # v114 = ptr(arg0, v15)
                # v115 = ptr(v47, v15)
                for i0, i1 in T.Parallel(16, 16):
                    v47[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v109) + v15)] = (arg0[(((T.cast(((T.cast((((((v39) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26))) * (arg5)) + ((v90) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30))))) + (v106)), T.int32)) * (v23)), T.int64)) // (v16)) + v15)])
                # v116 = ptr(arg0, v14)
                # v117 = ptr(v47, v14)
                for i0, i1 in T.Parallel(16, 16):
                    v47[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v109) + v14)] = (arg0[(((T.cast(((T.cast((((((v39) + ((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26))) * (arg5)) + ((v90) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30))))) + (v106)), T.int32)) * (v23)), T.int64)) // (v16)) + v14)])
            v118 = T.cast(v88, T.int32)
            v119 = v118 * v11
            # v120 = ptr(v37, v119)
            v121 = v118 * v10
            # v122 = ptr(v38, v121)
            for v123 in T.serial(0, 16):
                v124 = v123 * v18
                # v125 = ptr(v37, v124)
                for v126 in T.serial(0, 8, 4):
                    v127 = T.cast(v126, T.int32)
                    v128 = v126 * v23
                    v129 = T.cast(v128, T.int64)
                    v130 = v129 // v16
                    # v131 = ptr(v46, v130)
                    # v132 = ptr(v37, _138)
                    for i0, i1 in T.Parallel(16, 16):
                        v46[((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v130)] = (v37[((v119 + v124) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v30)) + (v127)), T.int32)) * (v23)), T.int64)) // (v16)))])
                    # v133 = ptr(v37, v22)
                    # v134 = ptr(v46, v22)
                    for i0, i1 in T.Parallel(16, 16):
                        v46[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v130) + v22)] = (v37[(((v119 + v124) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v30)) + (v127)), T.int32)) * (v23)), T.int64)) // (v16))) + v22)])
                    # v135 = ptr(v37, v15)
                    # v136 = ptr(v46, v15)
                    for i0, i1 in T.Parallel(16, 16):
                        v46[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v130) + v15)] = (v37[(((v119 + v124) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v30)) + (v127)), T.int32)) * (v23)), T.int64)) // (v16))) + v15)])
                    # v137 = ptr(v37, v14)
                    # v138 = ptr(v46, v14)
                    for i0, i1 in T.Parallel(16, 16):
                        v46[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v130) + v14)] = (v37[(((v119 + v124) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v30)) + (v127)), T.int32)) * (v23)), T.int64)) // (v16))) + v14)])
                v139 = v123 * v17
                # v140 = ptr(v38, v139)
                for v141 in T.serial(0, 16, 4):
                    v142 = T.cast(v141, T.int32)
                    v143 = v141 * v23
                    v144 = T.cast(v143, T.int64)
                    v145 = v144 // v16
                    # v146 = ptr(v45, v145)
                    # v147 = ptr(v38, _138)
                    for i0, i1 in T.Parallel(16, 16):
                        v45[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v19))) + v145)] = (v38[((v121 + v139) + ((T.cast(((T.cast((((T.cast((((0 + i0))), T.int32)) * (v29)) + (v142)), T.int32)) * (v23)), T.int64)) // (v16)))])
                    # v148 = ptr(v38, v22)
                    # v149 = ptr(v45, v22)
                    for i0, i1 in T.Parallel(16, 16):
                        v45[(((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v19))) + v145) + v22)] = (v38[(((v121 + v139) + ((T.cast(((T.cast((((T.cast((((0 + i0))), T.int32)) * (v29)) + (v142)), T.int32)) * (v23)), T.int64)) // (v16))) + v22)])
                    # v150 = ptr(v38, v15)
                    # v151 = ptr(v45, v15)
                    for i0, i1 in T.Parallel(16, 16):
                        v45[(((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v19))) + v145) + v15)] = (v38[(((v121 + v139) + ((T.cast(((T.cast((((T.cast((((0 + i0))), T.int32)) * (v29)) + (v142)), T.int32)) * (v23)), T.int64)) // (v16))) + v15)])
                    # v152 = ptr(v38, v14)
                    # v153 = ptr(v45, v14)
                    for i0, i1 in T.Parallel(16, 16):
                        v45[(((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v19))) + v145) + v14)] = (v38[(((v121 + v139) + ((T.cast(((T.cast((((T.cast((((0 + i0))), T.int32)) * (v29)) + (v142)), T.int32)) * (v23)), T.int64)) // (v16))) + v14)])
                for v154 in T.serial(0, 8):
                    for v155 in T.serial(0, 16):
                        # v156 = ptr(v46, _128)
                        # v157 = ptr(v45, _133)
                        v158 = v154 * v19
                        v159 = v158 + v155
                        # v160 = ptr(v44, _143)
                        for i0, i1 in T.Parallel(16, 16):
                            v44[(((((0 + i0))) * (v11)) + (((((0 + i1))) * (v18)) + (v159)))] = (((v46[(((((0 + i0))) * (v18)) + (((((0 + i1))) * (v13)) + (v154)))]) * (v45[(((((0 + i0))) * (v17)) + (((((0 + i1))) * (v19)) + (v155)))])) + (v44[(((((0 + i0))) * (v11)) + (((((0 + i1))) * (v18)) + (v159)))]))
            for v161 in T.serial(0, 8):
                v162 = T.cast(v161, T.int32)
                # v163 = ptr(v47, _128)
                v164 = v91 * v11
                # v165 = ptr(v37, _135)
                for i0, i1 in T.Parallel(16, 16):
                    v37[((v164) + (((T.cast(((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) % (v26)) == (v31)), (v31), (v30))) + (v162)), T.int32)) * (v18)) + (T.cast(((((T.cast((((0 + i1))), T.int32)) * (v29)) + (T.cast((((0 + i0))), T.int32))) // (v26)), T.int32))))] = (v47[(((((0 + i0))) * (v18)) + (((((0 + i1))) * (v13)) + (v161)))])
        # v166 = ptr(v46, _52)
        # v167 = ptr(v46, _55)
        # v168 = ptr(v45, _85)
        # v169 = ptr(v45, _88)
        for v170 in T.serial(0, 16):
            v171 = v170 * v18
            # v172 = ptr(v37, v171)
            for v173 in T.serial(0, 8, 4):
                v174 = T.cast(v173, T.int32)
                v175 = v173 * v23
                v176 = T.cast(v175, T.int64)
                v177 = v176 // v16
                # v178 = ptr(v46, v177)
                # v179 = ptr(v37, _109)
                for i0, i1 in T.Parallel(16, 16):
                    v46[((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v177)] = (v37[((v11 + v171) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v30)) + (v174)), T.int32)) * (v23)), T.int64)) // (v16)))])
                # v180 = ptr(v37, v22)
                # v181 = ptr(v46, v22)
                for i0, i1 in T.Parallel(16, 16):
                    v46[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v177) + v22)] = (v37[(((v11 + v171) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v30)) + (v174)), T.int32)) * (v23)), T.int64)) // (v16))) + v22)])
                # v182 = ptr(v37, v15)
                # v183 = ptr(v46, v15)
                for i0, i1 in T.Parallel(16, 16):
                    v46[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v177) + v15)] = (v37[(((v11 + v171) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v30)) + (v174)), T.int32)) * (v23)), T.int64)) // (v16))) + v15)])
                # v184 = ptr(v37, v14)
                # v185 = ptr(v46, v14)
                for i0, i1 in T.Parallel(16, 16):
                    v46[(((((((0 + i0))) * (v18)) + ((((0 + i1))) * (v13))) + v177) + v14)] = (v37[(((v11 + v171) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v30)) + (v174)), T.int32)) * (v23)), T.int64)) // (v16))) + v14)])
            v186 = v170 * v17
            # v187 = ptr(v38, v186)
            for v188 in T.serial(0, 16, 4):
                v189 = T.cast(v188, T.int32)
                v190 = v188 * v23
                v191 = T.cast(v190, T.int64)
                v192 = v191 // v16
                # v193 = ptr(v45, v192)
                # v194 = ptr(v38, _109)
                for i0, i1 in T.Parallel(16, 16):
                    v45[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v19))) + v192)] = (v38[((v10 + v186) + ((T.cast(((T.cast((((T.cast((((0 + i0))), T.int32)) * (v29)) + (v189)), T.int32)) * (v23)), T.int64)) // (v16)))])
                # v195 = ptr(v38, v22)
                # v196 = ptr(v45, v22)
                for i0, i1 in T.Parallel(16, 16):
                    v45[(((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v19))) + v192) + v22)] = (v38[(((v10 + v186) + ((T.cast(((T.cast((((T.cast((((0 + i0))), T.int32)) * (v29)) + (v189)), T.int32)) * (v23)), T.int64)) // (v16))) + v22)])
                # v197 = ptr(v38, v15)
                # v198 = ptr(v45, v15)
                for i0, i1 in T.Parallel(16, 16):
                    v45[(((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v19))) + v192) + v15)] = (v38[(((v10 + v186) + ((T.cast(((T.cast((((T.cast((((0 + i0))), T.int32)) * (v29)) + (v189)), T.int32)) * (v23)), T.int64)) // (v16))) + v15)])
                # v199 = ptr(v38, v14)
                # v200 = ptr(v45, v14)
                for i0, i1 in T.Parallel(16, 16):
                    v45[(((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v19))) + v192) + v14)] = (v38[(((v10 + v186) + ((T.cast(((T.cast((((T.cast((((0 + i0))), T.int32)) * (v29)) + (v189)), T.int32)) * (v23)), T.int64)) // (v16))) + v14)])
            for v201 in T.serial(0, 8):
                for v202 in T.serial(0, 16):
                    # v203 = ptr(v46, _99)
                    # v204 = ptr(v45, _104)
                    v205 = v201 * v19
                    v206 = v205 + v202
                    # v207 = ptr(v44, _114)
                    for i0, i1 in T.Parallel(16, 16):
                        v44[(((((0 + i0))) * (v11)) + (((((0 + i1))) * (v18)) + (v206)))] = (((v46[(((((0 + i0))) * (v18)) + (((((0 + i1))) * (v13)) + (v201)))]) * (v45[(((((0 + i0))) * (v17)) + (((((0 + i1))) * (v19)) + (v202)))])) + (v44[(((((0 + i0))) * (v11)) + (((((0 + i1))) * (v18)) + (v206)))]))
        for v208 in T.serial(0, 8):
            v209 = T.cast(v208, T.int32)
            # v210 = ptr(v44, _98)
            # v211 = ptr(v44, _100)
            v212 = v208 * v19
            # v213 = ptr(v44, v212)
            for v214 in T.serial(0, 16, 4):
                v215 = T.cast(v214, T.int32)
                # v216 = ptr(arg2, _113)
                v217 = v214 * v23
                v218 = T.cast(v217, T.int64)
                v219 = v218 // v16
                # v220 = ptr(v44, v219)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[((T.cast(((T.cast((((((v39) + ((T.cast((((0 + i1))), T.int32)) * (v30))) + (v209)) * (arg4)) + (((v40) + ((T.cast((((0 + i0))), T.int32)) * (v29))) + (v215))), T.int32)) * (v23)), T.int64)) // (v16))] = (v44[(((((((0 + i0))) * (v11)) + ((((0 + i1))) * (v18))) + v212) + v219)])
                # v221 = ptr(v44, v22)
                # v222 = ptr(arg2, v22)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v39) + ((T.cast((((0 + i1))), T.int32)) * (v30))) + (v209)) * (arg4)) + (((v40) + ((T.cast((((0 + i0))), T.int32)) * (v29))) + (v215))), T.int32)) * (v23)), T.int64)) // (v16)) + v22)] = (v44[((((((((0 + i0))) * (v11)) + ((((0 + i1))) * (v18))) + v212) + v219) + v22)])
                # v223 = ptr(v44, v15)
                # v224 = ptr(arg2, v15)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v39) + ((T.cast((((0 + i1))), T.int32)) * (v30))) + (v209)) * (arg4)) + (((v40) + ((T.cast((((0 + i0))), T.int32)) * (v29))) + (v215))), T.int32)) * (v23)), T.int64)) // (v16)) + v15)] = (v44[((((((((0 + i0))) * (v11)) + ((((0 + i1))) * (v18))) + v212) + v219) + v15)])
                # v225 = ptr(v44, v14)
                # v226 = ptr(arg2, v14)
                for i0, i1 in T.Parallel(16, 16):
                    arg2[(((T.cast(((T.cast((((((v39) + ((T.cast((((0 + i1))), T.int32)) * (v30))) + (v209)) * (arg4)) + (((v40) + ((T.cast((((0 + i0))), T.int32)) * (v29))) + (v215))), T.int32)) * (v23)), T.int64)) // (v16)) + v14)] = (v44[((((((((0 + i0))) * (v11)) + ((((0 + i1))) * (v18))) + v212) + v219) + v14)])

_compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async = None
def run(*args):
    global _compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async
    if _compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async is None:
        _compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async = tilelang.compile(launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async(*args)

