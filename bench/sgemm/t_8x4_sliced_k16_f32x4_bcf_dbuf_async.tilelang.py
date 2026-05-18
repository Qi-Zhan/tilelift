import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 63
    v1 = 64
    v2 = arg4 + v0
    v3 = v2 // v1
    v4 = arg3 + v0
    v5 = v4 // v1
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 4
        v9 = 1024
        v10 = 0
        v11 = 8
        v12 = 3
        v13 = 2
        v14 = 4
        v15 = 64
        v16 = 256
        v17 = 32
        v18 = 64
        v19 = 1
        v20 = -1
        v21 = 15
        v22 = 16
        v23 = 2
        v24 = 1
        v25 = 0.0
        v26 = 4
        v27 = 8
        v28 = 0
        v29 = block_x
        v30 = block_y
        v31 = arg5 + v21
        v32 = v31 // v22
        v33 = T.cast(v32, T.int32)
        v34 = T.alloc_shared((2048,), T.float32)
        v35 = T.alloc_shared((2048,), T.float32)
        v36 = v30 * v18
        v37 = v29 * v18
        # v38 = ptr(v35, v10)
        # v39 = ptr(v34, v9)
        # v40 = ptr(v35, v9)
        v41 = T.alloc_shared((4096,), T.float32)
        v42 = T.alloc_shared((512,), T.float32)
        v43 = T.alloc_shared((1024,), T.float32)
        v44 = T.alloc_shared((1024,), T.float32)
        for v45 in T.serial(0, 8):
            for v46 in T.serial(0, 4):
                v47 = v45 * v8
                v48 = v47 + v46
                # v49 = ptr(v41, _121)
                for i0, i1 in T.Parallel(16, 8):
                    v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v48)))] = (v25)
        # v50 = ptr(v35, _50)
        for v51 in T.serial(0, 8, 4):
            v52 = T.cast(v51, T.int32)
            # v53 = ptr(v35, _121)
            # v54 = ptr(arg1, _127)
            for i0, i1 in T.Parallel(16, 8):
                v35[((v10 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v52)), T.int32)) * (v8)), T.int64)) // (v14)))] = (arg1[((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v52)), T.int32)) * (v8)), T.int64)) // (v14))])
            # v55 = ptr(arg1, v19)
            # v56 = ptr(v35, v19)
            for i0, i1 in T.Parallel(16, 8):
                v35[(((v10 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v52)), T.int32)) * (v8)), T.int64)) // (v14))) + v19)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v52)), T.int32)) * (v8)), T.int64)) // (v14)) + v19)])
            # v57 = ptr(arg1, v13)
            # v58 = ptr(v35, v13)
            for i0, i1 in T.Parallel(16, 8):
                v35[(((v10 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v52)), T.int32)) * (v8)), T.int64)) // (v14))) + v13)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v52)), T.int32)) * (v8)), T.int64)) // (v14)) + v13)])
            # v59 = ptr(arg1, v12)
            # v60 = ptr(v35, v12)
            for i0, i1 in T.Parallel(16, 8):
                v35[(((v10 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v52)), T.int32)) * (v8)), T.int64)) // (v14))) + v12)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v52)), T.int32)) * (v8)), T.int64)) // (v14)) + v12)])
        # v61 = ptr(v44, _52)
        # v62 = ptr(v44, _55)
        for v63 in T.serial(0, 8, 4):
            v64 = T.cast(v63, T.int32)
            v65 = v63 * v8
            v66 = T.cast(v65, T.int64)
            v67 = v66 // v14
            # v68 = ptr(v44, v67)
            # v69 = ptr(arg0, _125)
            for i0, i1 in T.Parallel(16, 8):
                v44[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v67)] = (arg0[((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27)))) + (v64)), T.int32)) * (v8)), T.int64)) // (v14))])
            # v70 = ptr(arg0, v19)
            # v71 = ptr(v44, v19)
            for i0, i1 in T.Parallel(16, 8):
                v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v67) + v19)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27)))) + (v64)), T.int32)) * (v8)), T.int64)) // (v14)) + v19)])
            # v72 = ptr(arg0, v13)
            # v73 = ptr(v44, v13)
            for i0, i1 in T.Parallel(16, 8):
                v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v67) + v13)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27)))) + (v64)), T.int32)) * (v8)), T.int64)) // (v14)) + v13)])
            # v74 = ptr(arg0, v12)
            # v75 = ptr(v44, v12)
            for i0, i1 in T.Parallel(16, 8):
                v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v67) + v12)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27)))) + (v64)), T.int32)) * (v8)), T.int64)) // (v14)) + v12)])
        # v76 = ptr(v34, _70)
        # v77 = ptr(v44, _77)
        for i0, i1, i2 in T.Parallel(16, 8, 8):
            v34[((v10) + (((((((0 + i2)))) + (((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))), T.int32))))) * (((v15)))) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23)), T.int32))))))] = (v44[(((((((0 + i0))) * (v15)))) + (((((((0 + i1))) * (v11)))) + ((((0 + i2))))))])
        for v78 in T.serial(1, v33):
            # v79 = ptr(v42, _114)
            # v80 = ptr(v42, _117)
            # v81 = ptr(v42, v12)
            # v82 = ptr(v42, v13)
            # v83 = ptr(v42, v19)
            # v84 = ptr(v43, _52)
            # v85 = ptr(v43, _55)
            # v86 = ptr(v43, v8)
            # v87 = ptr(v43, v12)
            # v88 = ptr(v43, v13)
            # v89 = ptr(v43, v19)
            # v90 = ptr(v43, v12)
            # v91 = ptr(v43, v13)
            # v92 = ptr(v43, v19)
            v93 = T.cast(v78, T.int32)
            v94 = v93 + v20
            v95 = v94 & v24
            v96 = v93 & v24
            v97 = v93 * v22
            v98 = T.cast(v96, T.int32)
            v99 = v98 * v9
            # v100 = ptr(v35, v99)
            # v101 = ptr(v35, _50)
            for v102 in T.serial(0, 8, 4):
                v103 = T.cast(v102, T.int32)
                # v104 = ptr(v35, _170)
                # v105 = ptr(arg1, _176)
                for i0, i1 in T.Parallel(16, 8):
                    v35[((v99 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v103)), T.int32)) * (v8)), T.int64)) // (v14)))] = (arg1[((T.cast(((T.cast((((((v97) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v103)), T.int32)) * (v8)), T.int64)) // (v14))])
                # v106 = ptr(arg1, v19)
                # v107 = ptr(v35, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v35[(((v99 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v103)), T.int32)) * (v8)), T.int64)) // (v14))) + v19)] = (arg1[(((T.cast(((T.cast((((((v97) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v103)), T.int32)) * (v8)), T.int64)) // (v14)) + v19)])
                # v108 = ptr(arg1, v13)
                # v109 = ptr(v35, v13)
                for i0, i1 in T.Parallel(16, 8):
                    v35[(((v99 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v103)), T.int32)) * (v8)), T.int64)) // (v14))) + v13)] = (arg1[(((T.cast(((T.cast((((((v97) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v103)), T.int32)) * (v8)), T.int64)) // (v14)) + v13)])
                # v110 = ptr(arg1, v12)
                # v111 = ptr(v35, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v35[(((v99 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v103)), T.int32)) * (v8)), T.int64)) // (v14))) + v12)] = (arg1[(((T.cast(((T.cast((((((v97) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v103)), T.int32)) * (v8)), T.int64)) // (v14)) + v12)])
            for v112 in T.serial(0, 8, 4):
                v113 = T.cast(v112, T.int32)
                v114 = v112 * v8
                v115 = T.cast(v114, T.int64)
                v116 = v115 // v14
                # v117 = ptr(v44, v116)
                # v118 = ptr(arg0, _174)
                for i0, i1 in T.Parallel(16, 8):
                    v44[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v116)] = (arg0[((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + ((v97) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))))) + (v113)), T.int32)) * (v8)), T.int64)) // (v14))])
                # v119 = ptr(arg0, v19)
                # v120 = ptr(v44, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v116) + v19)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + ((v97) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))))) + (v113)), T.int32)) * (v8)), T.int64)) // (v14)) + v19)])
                # v121 = ptr(arg0, v13)
                # v122 = ptr(v44, v13)
                for i0, i1 in T.Parallel(16, 8):
                    v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v116) + v13)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + ((v97) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))))) + (v113)), T.int32)) * (v8)), T.int64)) // (v14)) + v13)])
                # v123 = ptr(arg0, v12)
                # v124 = ptr(v44, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v116) + v12)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + ((v97) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))))) + (v113)), T.int32)) * (v8)), T.int64)) // (v14)) + v12)])
            v125 = T.cast(v95, T.int32)
            v126 = v125 * v9
            # v127 = ptr(v34, v126)
            # v128 = ptr(v35, v126)
            for v129 in T.serial(0, 16):
                v130 = v129 * v15
                # v131 = ptr(v34, v130)
                # v132 = ptr(v34, _166)
                for i0, i1 in T.Parallel(16, 8):
                    v43[(((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11)))] = (v34[((v126 + v130) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v14)))])
                # v133 = ptr(v34, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v19)] = (v34[(((v126 + v130) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v14))) + v19)])
                # v134 = ptr(v34, v13)
                for i0, i1 in T.Parallel(16, 8):
                    v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v13)] = (v34[(((v126 + v130) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v14))) + v13)])
                # v135 = ptr(v34, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v12)] = (v34[(((v126 + v130) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v14))) + v12)])
                # v136 = ptr(v34, _175)
                for i0, i1 in T.Parallel(16, 8):
                    v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v8)] = (v34[((v126 + v130) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v14)))])
                # v137 = ptr(v34, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v8) + v19)] = (v34[(((v126 + v130) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v19)])
                # v138 = ptr(v34, v13)
                for i0, i1 in T.Parallel(16, 8):
                    v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v8) + v13)] = (v34[(((v126 + v130) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v13)])
                # v139 = ptr(v34, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v8) + v12)] = (v34[(((v126 + v130) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v12)])
                # v140 = ptr(v35, v130)
                # v141 = ptr(v35, _185)
                for i0, i1 in T.Parallel(16, 8):
                    v42[(((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8)))] = (v35[((v126 + v130) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v14)))])
                # v142 = ptr(v35, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v19)] = (v35[(((v126 + v130) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v19)])
                # v143 = ptr(v35, v13)
                for i0, i1 in T.Parallel(16, 8):
                    v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v13)] = (v35[(((v126 + v130) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v13)])
                # v144 = ptr(v35, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v12)] = (v35[(((v126 + v130) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v12)])
                for v145 in T.serial(0, 8):
                    for v146 in T.serial(0, 4):
                        # v147 = ptr(v43, _196)
                        # v148 = ptr(v42, _201)
                        v149 = v145 * v8
                        v150 = v149 + v146
                        # v151 = ptr(v41, _211)
                        for i0, i1 in T.Parallel(16, 8):
                            v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v150)))] = (((v43[(((((0 + i0))) * (v15)) + (((((0 + i1))) * (v11)) + (v145)))]) * (v42[(((((0 + i0))) * (v17)) + (((((0 + i1))) * (v8)) + (v146)))])) + (v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v150)))]))
            for v152 in T.serial(0, 8):
                v153 = T.cast(v152, T.int32)
                # v154 = ptr(v44, _169)
                # v155 = ptr(v34, _175)
                for i0, i1 in T.Parallel(16, 8):
                    v34[((v99) + (((T.cast(((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))) + (v153)), T.int32)) * (v15)) + (T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23)), T.int32))))] = (v44[(((((0 + i0))) * (v15)) + (((((0 + i1))) * (v11)) + (v152)))])
        # v156 = ptr(v43, _52)
        # v157 = ptr(v43, _55)
        # v158 = ptr(v43, v19)
        # v159 = ptr(v43, v13)
        # v160 = ptr(v43, v12)
        # v161 = ptr(v43, v8)
        # v162 = ptr(v43, v19)
        # v163 = ptr(v43, v13)
        # v164 = ptr(v43, v12)
        # v165 = ptr(v42, _104)
        # v166 = ptr(v42, _106)
        # v167 = ptr(v42, v19)
        # v168 = ptr(v42, v13)
        # v169 = ptr(v42, v12)
        for v170 in T.serial(0, 16):
            v171 = v170 * v15
            # v172 = ptr(v34, v171)
            # v173 = ptr(v34, _116)
            for i0, i1 in T.Parallel(16, 8):
                v43[(((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11)))] = (v34[((v9 + v171) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v14)))])
            # v174 = ptr(v34, v19)
            for i0, i1 in T.Parallel(16, 8):
                v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v19)] = (v34[(((v9 + v171) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v14))) + v19)])
            # v175 = ptr(v34, v13)
            for i0, i1 in T.Parallel(16, 8):
                v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v13)] = (v34[(((v9 + v171) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v14))) + v13)])
            # v176 = ptr(v34, v12)
            for i0, i1 in T.Parallel(16, 8):
                v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v12)] = (v34[(((v9 + v171) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v14))) + v12)])
            # v177 = ptr(v34, _125)
            for i0, i1 in T.Parallel(16, 8):
                v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v8)] = (v34[((v9 + v171) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v14)))])
            # v178 = ptr(v34, v19)
            for i0, i1 in T.Parallel(16, 8):
                v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v8) + v19)] = (v34[(((v9 + v171) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v19)])
            # v179 = ptr(v34, v13)
            for i0, i1 in T.Parallel(16, 8):
                v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v8) + v13)] = (v34[(((v9 + v171) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v13)])
            # v180 = ptr(v34, v12)
            for i0, i1 in T.Parallel(16, 8):
                v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v11))) + v8) + v12)] = (v34[(((v9 + v171) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v12)])
            # v181 = ptr(v35, v171)
            # v182 = ptr(v35, _135)
            for i0, i1 in T.Parallel(16, 8):
                v42[(((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8)))] = (v35[((v9 + v171) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v14)))])
            # v183 = ptr(v35, v19)
            for i0, i1 in T.Parallel(16, 8):
                v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v19)] = (v35[(((v9 + v171) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v19)])
            # v184 = ptr(v35, v13)
            for i0, i1 in T.Parallel(16, 8):
                v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v13)] = (v35[(((v9 + v171) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v13)])
            # v185 = ptr(v35, v12)
            for i0, i1 in T.Parallel(16, 8):
                v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v12)] = (v35[(((v9 + v171) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v14))) + v12)])
            for v186 in T.serial(0, 8):
                for v187 in T.serial(0, 4):
                    # v188 = ptr(v43, _146)
                    # v189 = ptr(v42, _151)
                    v190 = v186 * v8
                    v191 = v190 + v187
                    # v192 = ptr(v41, _161)
                    for i0, i1 in T.Parallel(16, 8):
                        v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v191)))] = (((v43[(((((0 + i0))) * (v15)) + (((((0 + i1))) * (v11)) + (v186)))]) * (v42[(((((0 + i0))) * (v17)) + (((((0 + i1))) * (v8)) + (v187)))])) + (v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v191)))]))
        for v193 in T.serial(0, 8):
            v194 = T.cast(v193, T.int32)
            # v195 = ptr(arg2, _122)
            # v196 = ptr(v41, _125)
            # v197 = ptr(v41, _127)
            v198 = v193 * v8
            # v199 = ptr(v41, v198)
            for i0, i1 in T.Parallel(16, 8):
                arg2[((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (v27))) + (v194)) * (arg4)) + ((v37) + ((T.cast((((0 + i0))), T.int32)) * (v26)))), T.int32)) * (v8)), T.int64)) // (v14))] = (v41[((((((0 + i0))) * (v16)) + ((((0 + i1))) * (v17))) + v198)])
            # v200 = ptr(v41, v19)
            # v201 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 8):
                arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (v27))) + (v194)) * (arg4)) + ((v37) + ((T.cast((((0 + i0))), T.int32)) * (v26)))), T.int32)) * (v8)), T.int64)) // (v14)) + v19)] = (v41[(((((((0 + i0))) * (v16)) + ((((0 + i1))) * (v17))) + v198) + v19)])
            # v202 = ptr(v41, v13)
            # v203 = ptr(arg2, v13)
            for i0, i1 in T.Parallel(16, 8):
                arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (v27))) + (v194)) * (arg4)) + ((v37) + ((T.cast((((0 + i0))), T.int32)) * (v26)))), T.int32)) * (v8)), T.int64)) // (v14)) + v13)] = (v41[(((((((0 + i0))) * (v16)) + ((((0 + i1))) * (v17))) + v198) + v13)])
            # v204 = ptr(v41, v12)
            # v205 = ptr(arg2, v12)
            for i0, i1 in T.Parallel(16, 8):
                arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (v27))) + (v194)) * (arg4)) + ((v37) + ((T.cast((((0 + i0))), T.int32)) * (v26)))), T.int32)) * (v8)), T.int64)) // (v14)) + v12)] = (v41[(((((((0 + i0))) * (v16)) + ((((0 + i1))) * (v17))) + v198) + v12)])

_compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async = None
def run(*args):
    global _compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async
    if _compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async is None:
        _compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async = tilelang.compile(launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf_async(*args)

