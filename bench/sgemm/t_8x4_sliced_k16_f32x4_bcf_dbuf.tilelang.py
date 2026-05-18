import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32, arg5: T.int32):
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
        v11 = 3
        v12 = 2
        v13 = 4
        v14 = 8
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
        # v51 = ptr(v44, _52)
        # v52 = ptr(v44, _55)
        for v53 in T.serial(0, 8, 4):
            v54 = T.cast(v53, T.int32)
            # v55 = ptr(v35, _121)
            # v56 = ptr(arg1, _127)
            for i0, i1 in T.Parallel(16, 8):
                v35[((v10 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v54)), T.int32)) * (v8)), T.int64)) // (v13)))] = (arg1[((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v54)), T.int32)) * (v8)), T.int64)) // (v13))])
            # v57 = ptr(arg1, v19)
            # v58 = ptr(v35, v19)
            for i0, i1 in T.Parallel(16, 8):
                v35[(((v10 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v54)), T.int32)) * (v8)), T.int64)) // (v13))) + v19)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v54)), T.int32)) * (v8)), T.int64)) // (v13)) + v19)])
            # v59 = ptr(arg1, v12)
            # v60 = ptr(v35, v12)
            for i0, i1 in T.Parallel(16, 8):
                v35[(((v10 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v54)), T.int32)) * (v8)), T.int64)) // (v13))) + v12)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v54)), T.int32)) * (v8)), T.int64)) // (v13)) + v12)])
            # v61 = ptr(arg1, v11)
            # v62 = ptr(v35, v11)
            for i0, i1 in T.Parallel(16, 8):
                v35[(((v10 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v54)), T.int32)) * (v8)), T.int64)) // (v13))) + v11)] = (arg1[(((T.cast(((T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v54)), T.int32)) * (v8)), T.int64)) // (v13)) + v11)])
            v63 = v53 * v8
            v64 = T.cast(v63, T.int64)
            v65 = v64 // v13
            # v66 = ptr(v44, v65)
            # v67 = ptr(arg0, _147)
            for i0, i1 in T.Parallel(16, 8):
                v44[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v65)] = (arg0[((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27)))) + (v54)), T.int32)) * (v8)), T.int64)) // (v13))])
            # v68 = ptr(arg0, v19)
            # v69 = ptr(v44, v19)
            for i0, i1 in T.Parallel(16, 8):
                v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v65) + v19)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27)))) + (v54)), T.int32)) * (v8)), T.int64)) // (v13)) + v19)])
            # v70 = ptr(arg0, v12)
            # v71 = ptr(v44, v12)
            for i0, i1 in T.Parallel(16, 8):
                v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v65) + v12)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27)))) + (v54)), T.int32)) * (v8)), T.int64)) // (v13)) + v12)])
            # v72 = ptr(arg0, v11)
            # v73 = ptr(v44, v11)
            for i0, i1 in T.Parallel(16, 8):
                v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v65) + v11)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27)))) + (v54)), T.int32)) * (v8)), T.int64)) // (v13)) + v11)])
        # v74 = ptr(v34, _70)
        # v75 = ptr(v44, _77)
        for i0, i1, i2 in T.Parallel(16, 8, 8):
            v34[((v10) + (((((((0 + i2)))) + (((T.cast((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))), T.int32))))) * (((v15)))) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23)), T.int32))))))] = (v44[(((((((0 + i0))) * (v15)))) + (((((((0 + i1))) * (v14)))) + ((((0 + i2))))))])
        for v76 in T.serial(1, v33):
            # v77 = ptr(v42, _114)
            # v78 = ptr(v42, _117)
            # v79 = ptr(v42, v11)
            # v80 = ptr(v42, v12)
            # v81 = ptr(v42, v19)
            # v82 = ptr(v43, _52)
            # v83 = ptr(v43, _55)
            # v84 = ptr(v43, v8)
            # v85 = ptr(v43, v11)
            # v86 = ptr(v43, v12)
            # v87 = ptr(v43, v19)
            # v88 = ptr(v43, v11)
            # v89 = ptr(v43, v12)
            # v90 = ptr(v43, v19)
            v91 = T.cast(v76, T.int32)
            v92 = v91 + v20
            v93 = v92 & v24
            v94 = v91 & v24
            v95 = v91 * v22
            v96 = T.cast(v94, T.int32)
            v97 = v96 * v9
            # v98 = ptr(v35, v97)
            # v99 = ptr(v35, _50)
            for v100 in T.serial(0, 8, 4):
                v101 = T.cast(v100, T.int32)
                # v102 = ptr(v35, _170)
                # v103 = ptr(arg1, _176)
                for i0, i1 in T.Parallel(16, 8):
                    v35[((v97 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v101)), T.int32)) * (v8)), T.int64)) // (v13)))] = (arg1[((T.cast(((T.cast((((((v95) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v101)), T.int32)) * (v8)), T.int64)) // (v13))])
                # v104 = ptr(arg1, v19)
                # v105 = ptr(v35, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v35[(((v97 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v101)), T.int32)) * (v8)), T.int64)) // (v13))) + v19)] = (arg1[(((T.cast(((T.cast((((((v95) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v101)), T.int32)) * (v8)), T.int64)) // (v13)) + v19)])
                # v106 = ptr(arg1, v12)
                # v107 = ptr(v35, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v35[(((v97 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v101)), T.int32)) * (v8)), T.int64)) // (v13))) + v12)] = (arg1[(((T.cast(((T.cast((((((v95) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v101)), T.int32)) * (v8)), T.int64)) // (v13)) + v12)])
                # v108 = ptr(arg1, v11)
                # v109 = ptr(v35, v11)
                for i0, i1 in T.Parallel(16, 8):
                    v35[(((v97 + ((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v15))) + ((T.cast(((T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)) + (v101)), T.int32)) * (v8)), T.int64)) // (v13))) + v11)] = (arg1[(((T.cast(((T.cast((((((v95) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v27))) * (arg4)) + ((v37) + (((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v27)))) + (v101)), T.int32)) * (v8)), T.int64)) // (v13)) + v11)])
                v110 = v100 * v8
                v111 = T.cast(v110, T.int64)
                v112 = v111 // v13
                # v113 = ptr(v44, v112)
                # v114 = ptr(arg0, _196)
                for i0, i1 in T.Parallel(16, 8):
                    v44[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v112)] = (arg0[((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + ((v95) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))))) + (v101)), T.int32)) * (v8)), T.int64)) // (v13))])
                # v115 = ptr(arg0, v19)
                # v116 = ptr(v44, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v112) + v19)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + ((v95) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))))) + (v101)), T.int32)) * (v8)), T.int64)) // (v13)) + v19)])
                # v117 = ptr(arg0, v12)
                # v118 = ptr(v44, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v112) + v12)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + ((v95) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))))) + (v101)), T.int32)) * (v8)), T.int64)) // (v13)) + v12)])
                # v119 = ptr(arg0, v11)
                # v120 = ptr(v44, v11)
                for i0, i1 in T.Parallel(16, 8):
                    v44[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v112) + v11)] = (arg0[(((T.cast(((T.cast((((((v36) + ((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23))) * (arg5)) + ((v95) + (T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))))) + (v101)), T.int32)) * (v8)), T.int64)) // (v13)) + v11)])
            v121 = T.cast(v93, T.int32)
            v122 = v121 * v9
            # v123 = ptr(v34, v122)
            # v124 = ptr(v35, v122)
            for v125 in T.serial(0, 16):
                v126 = v125 * v15
                # v127 = ptr(v34, v126)
                # v128 = ptr(v34, _166)
                for i0, i1 in T.Parallel(16, 8):
                    v43[(((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14)))] = (v34[((v122 + v126) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v13)))])
                # v129 = ptr(v34, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v19)] = (v34[(((v122 + v126) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v13))) + v19)])
                # v130 = ptr(v34, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v12)] = (v34[(((v122 + v126) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v13))) + v12)])
                # v131 = ptr(v34, v11)
                for i0, i1 in T.Parallel(16, 8):
                    v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v11)] = (v34[(((v122 + v126) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v13))) + v11)])
                # v132 = ptr(v34, _175)
                for i0, i1 in T.Parallel(16, 8):
                    v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v8)] = (v34[((v122 + v126) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v13)))])
                # v133 = ptr(v34, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v8) + v19)] = (v34[(((v122 + v126) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v19)])
                # v134 = ptr(v34, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v8) + v12)] = (v34[(((v122 + v126) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v12)])
                # v135 = ptr(v34, v11)
                for i0, i1 in T.Parallel(16, 8):
                    v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v8) + v11)] = (v34[(((v122 + v126) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v11)])
                # v136 = ptr(v35, v126)
                # v137 = ptr(v35, _185)
                for i0, i1 in T.Parallel(16, 8):
                    v42[(((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8)))] = (v35[((v122 + v126) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v13)))])
                # v138 = ptr(v35, v19)
                for i0, i1 in T.Parallel(16, 8):
                    v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v19)] = (v35[(((v122 + v126) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v19)])
                # v139 = ptr(v35, v12)
                for i0, i1 in T.Parallel(16, 8):
                    v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v12)] = (v35[(((v122 + v126) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v12)])
                # v140 = ptr(v35, v11)
                for i0, i1 in T.Parallel(16, 8):
                    v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v11)] = (v35[(((v122 + v126) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v11)])
                for v141 in T.serial(0, 8):
                    for v142 in T.serial(0, 4):
                        # v143 = ptr(v43, _196)
                        # v144 = ptr(v42, _201)
                        v145 = v141 * v8
                        v146 = v145 + v142
                        # v147 = ptr(v41, _211)
                        for i0, i1 in T.Parallel(16, 8):
                            v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v146)))] = (((v43[(((((0 + i0))) * (v15)) + (((((0 + i1))) * (v14)) + (v141)))]) * (v42[(((((0 + i0))) * (v17)) + (((((0 + i1))) * (v8)) + (v142)))])) + (v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v146)))]))
            for v148 in T.serial(0, 8):
                v149 = T.cast(v148, T.int32)
                # v150 = ptr(v44, _169)
                # v151 = ptr(v34, _175)
                for i0, i1 in T.Parallel(16, 8):
                    v34[((v97) + (((T.cast(((T.if_then_else((((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) % (v23)) == (v28)), (v28), (v27))) + (v149)), T.int32)) * (v15)) + (T.cast(((((T.cast((((0 + i1))), T.int32)) * (v22)) + (T.cast((((0 + i0))), T.int32))) // (v23)), T.int32))))] = (v44[(((((0 + i0))) * (v15)) + (((((0 + i1))) * (v14)) + (v148)))])
        # v152 = ptr(v43, _52)
        # v153 = ptr(v43, _55)
        # v154 = ptr(v43, v19)
        # v155 = ptr(v43, v12)
        # v156 = ptr(v43, v11)
        # v157 = ptr(v43, v8)
        # v158 = ptr(v43, v19)
        # v159 = ptr(v43, v12)
        # v160 = ptr(v43, v11)
        # v161 = ptr(v42, _104)
        # v162 = ptr(v42, _106)
        # v163 = ptr(v42, v19)
        # v164 = ptr(v42, v12)
        # v165 = ptr(v42, v11)
        for v166 in T.serial(0, 16):
            v167 = v166 * v15
            # v168 = ptr(v34, v167)
            # v169 = ptr(v34, _116)
            for i0, i1 in T.Parallel(16, 8):
                v43[(((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14)))] = (v34[((v9 + v167) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v13)))])
            # v170 = ptr(v34, v19)
            for i0, i1 in T.Parallel(16, 8):
                v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v19)] = (v34[(((v9 + v167) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v13))) + v19)])
            # v171 = ptr(v34, v12)
            for i0, i1 in T.Parallel(16, 8):
                v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v12)] = (v34[(((v9 + v167) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v13))) + v12)])
            # v172 = ptr(v34, v11)
            for i0, i1 in T.Parallel(16, 8):
                v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v11)] = (v34[(((v9 + v167) + ((T.cast(((T.cast(((T.cast((((0 + i1))), T.int32)) * (v27)), T.int32)) * (v8)), T.int64)) // (v13))) + v11)])
            # v173 = ptr(v34, _125)
            for i0, i1 in T.Parallel(16, 8):
                v43[((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v8)] = (v34[((v9 + v167) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v13)))])
            # v174 = ptr(v34, v19)
            for i0, i1 in T.Parallel(16, 8):
                v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v8) + v19)] = (v34[(((v9 + v167) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v19)])
            # v175 = ptr(v34, v12)
            for i0, i1 in T.Parallel(16, 8):
                v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v8) + v12)] = (v34[(((v9 + v167) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v12)])
            # v176 = ptr(v34, v11)
            for i0, i1 in T.Parallel(16, 8):
                v43[(((((((0 + i0))) * (v15)) + ((((0 + i1))) * (v14))) + v8) + v11)] = (v34[(((v9 + v167) + ((T.cast(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v27)) + (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v11)])
            # v177 = ptr(v35, v167)
            # v178 = ptr(v35, _135)
            for i0, i1 in T.Parallel(16, 8):
                v42[(((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8)))] = (v35[((v9 + v167) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v13)))])
            # v179 = ptr(v35, v19)
            for i0, i1 in T.Parallel(16, 8):
                v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v19)] = (v35[(((v9 + v167) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v19)])
            # v180 = ptr(v35, v12)
            for i0, i1 in T.Parallel(16, 8):
                v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v12)] = (v35[(((v9 + v167) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v12)])
            # v181 = ptr(v35, v11)
            for i0, i1 in T.Parallel(16, 8):
                v42[((((((0 + i0))) * (v17)) + ((((0 + i1))) * (v8))) + v11)] = (v35[(((v9 + v167) + ((T.cast(((T.cast(((T.cast((((0 + i0))), T.int32)) * (v26)), T.int32)) * (v8)), T.int64)) // (v13))) + v11)])
            for v182 in T.serial(0, 8):
                for v183 in T.serial(0, 4):
                    # v184 = ptr(v43, _146)
                    # v185 = ptr(v42, _151)
                    v186 = v182 * v8
                    v187 = v186 + v183
                    # v188 = ptr(v41, _161)
                    for i0, i1 in T.Parallel(16, 8):
                        v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v187)))] = (((v43[(((((0 + i0))) * (v15)) + (((((0 + i1))) * (v14)) + (v182)))]) * (v42[(((((0 + i0))) * (v17)) + (((((0 + i1))) * (v8)) + (v183)))])) + (v41[(((((0 + i0))) * (v16)) + (((((0 + i1))) * (v17)) + (v187)))]))
        for v189 in T.serial(0, 8):
            v190 = T.cast(v189, T.int32)
            # v191 = ptr(arg2, _122)
            # v192 = ptr(v41, _125)
            # v193 = ptr(v41, _127)
            v194 = v189 * v8
            # v195 = ptr(v41, v194)
            for i0, i1 in T.Parallel(16, 8):
                arg2[((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (v27))) + (v190)) * (arg4)) + ((v37) + ((T.cast((((0 + i0))), T.int32)) * (v26)))), T.int32)) * (v8)), T.int64)) // (v13))] = (v41[((((((0 + i0))) * (v16)) + ((((0 + i1))) * (v17))) + v194)])
            # v196 = ptr(v41, v19)
            # v197 = ptr(arg2, v19)
            for i0, i1 in T.Parallel(16, 8):
                arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (v27))) + (v190)) * (arg4)) + ((v37) + ((T.cast((((0 + i0))), T.int32)) * (v26)))), T.int32)) * (v8)), T.int64)) // (v13)) + v19)] = (v41[(((((((0 + i0))) * (v16)) + ((((0 + i1))) * (v17))) + v194) + v19)])
            # v198 = ptr(v41, v12)
            # v199 = ptr(arg2, v12)
            for i0, i1 in T.Parallel(16, 8):
                arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (v27))) + (v190)) * (arg4)) + ((v37) + ((T.cast((((0 + i0))), T.int32)) * (v26)))), T.int32)) * (v8)), T.int64)) // (v13)) + v12)] = (v41[(((((((0 + i0))) * (v16)) + ((((0 + i1))) * (v17))) + v194) + v12)])
            # v200 = ptr(v41, v11)
            # v201 = ptr(arg2, v11)
            for i0, i1 in T.Parallel(16, 8):
                arg2[(((T.cast(((T.cast((((((v36) + ((T.cast((((0 + i1))), T.int32)) * (v27))) + (v190)) * (arg4)) + ((v37) + ((T.cast((((0 + i0))), T.int32)) * (v26)))), T.int32)) * (v8)), T.int64)) // (v13)) + v11)] = (v41[(((((((0 + i0))) * (v16)) + ((((0 + i1))) * (v17))) + v194) + v11)])

_compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf = None
def run(*args):
    global _compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf
    if _compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf is None:
        _compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf = tilelang.compile(launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_sgemm_t_8x4_sliced_k16_f32x4_bcf_dbuf(*args)

