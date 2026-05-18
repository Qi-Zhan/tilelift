import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf(arg0: T.Tensor((D0_0,), T.float16), arg1: T.Tensor((D1_0,), T.float16), arg2: T.Tensor((D2_0,), T.float16), arg3: T.int32, arg4: T.int32, arg5: T.int32):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = T.cast(v3, T.int32)
    v7 = T.cast(v5, T.int32)
    with T.Kernel(v6, v7, threads=128) as (block_x, block_y):
        v8 = 64
        v9 = 256
        v10 = 16
        v11 = 4352
        v12 = 136
        v13 = 1024
        v14 = 128
        v15 = 15
        v16 = 14
        v17 = 13
        v18 = 12
        v19 = 11
        v20 = 10
        v21 = 9
        v22 = 8
        v23 = 16
        v24 = 8
        v25 = 0.0
        v26 = 1
        v27 = 4
        v28 = 32
        v29 = 2
        v30 = 3
        v31 = 5
        v32 = 6
        v33 = 7
        v34 = 15
        v35 = 14
        v36 = 13
        v37 = 12
        v38 = 11
        v39 = 10
        v40 = 9
        v41 = True
        v42 = -1
        v43 = 32
        v44 = 4
        v45 = -1
        v46 = 31
        v47 = -32
        v48 = -128
        v49 = 2
        v50 = 3
        v51 = 5
        v52 = 6
        v53 = 7
        v54 = 0
        v55 = 1
        v56 = 128
        v57 = block_x
        v58 = T.cast(v57, T.int32)
        v59 = block_y
        v60 = T.cast(v59, T.int32)
        v61 = T.cast(arg3, T.int32)
        v62 = T.cast(arg4, T.int32)
        v63 = T.cast(arg5, T.int32)
        v64 = v47 - v63
        v65 = v63 + v46
        v66 = v65 < v54
        v67 = T.if_then_else(v66, v64, v65)
        v68 = v67 // v43
        v69 = v45 - v68
        v70 = T.if_then_else(v66, v69, v68)
        v71 = T.alloc_shared((8704,), T.float16)
        v72 = T.alloc_shared((8704,), T.float16)
        v73 = v57 * v56
        v74 = T.alloc_shared((16384,), T.float32)
        v75 = T.alloc_shared((4096,), T.float16)
        v76 = T.alloc_shared((2048,), T.float16)
        v77 = T.alloc_shared((1024,), T.float16)
        for v78 in T.serial(0, 16):
            for v79 in T.serial(0, 8):
                v80 = v78 * v22
                v81 = v80 + v79
                # v82 = ptr(v74, _65)
                for i0, i1 in T.Parallel(16, 8):
                    v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v81)))] = (v25)
        v83 = v60 * v14
        v84 = v83 - v61
        v85 = v84 >= v54
        v86 = v73 >= arg4
        v87 = v84 < v54
        v88 = v87 & v86
        v89 = v85 | v88
        v90 = v89 ^ v41
        for v91 in T.serial(0, 32, 8):
            v92 = v58 * v14
            # v93 = ptr(arg1, _70)
            # v94 = ptr(v72, _79)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v72[((v54) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (((v91) + ((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) * (v43))) + ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44))), ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44)))) * (v48)))))] = (T.if_then_else((v90), arg1[(((((v91) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v92)) + ((((((0 + i1))) * (v44)) + ((((0 + i0))) // (v44))) * (v62)))], 0))
            # v95 = ptr(arg1, _82)
            # v96 = ptr(v72, _87)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v72[((v54) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + ((((v91) + ((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) * (v43))) + ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44))), ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44)))) * (v48))) + (v55))))] = (T.if_then_else((v90), arg1[((((((v91) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v92)) + ((((((0 + i1))) * (v44)) + ((((0 + i0))) // (v44))) * (v62))) + (v55))], 0))
            # v97 = ptr(arg1, _90)
            # v98 = ptr(v72, _95)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v72[((v54) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + ((((v91) + ((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) * (v43))) + ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44))), ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44)))) * (v48))) + (v49))))] = (T.if_then_else((v90), arg1[((((((v91) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v92)) + ((((((0 + i1))) * (v44)) + ((((0 + i0))) // (v44))) * (v62))) + (v49))], 0))
            # v99 = ptr(arg1, _98)
            # v100 = ptr(v72, _103)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v72[((v54) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + ((((v91) + ((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) * (v43))) + ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44))), ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44)))) * (v48))) + (v50))))] = (T.if_then_else((v90), arg1[((((((v91) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v92)) + ((((((0 + i1))) * (v44)) + ((((0 + i0))) // (v44))) * (v62))) + (v50))], 0))
            # v101 = ptr(arg1, _105)
            # v102 = ptr(v72, _110)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v72[((v54) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + ((((v91) + ((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) * (v43))) + ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44))), ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44)))) * (v48))) + (v44))))] = (T.if_then_else((v90), arg1[((((((v91) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v92)) + ((((((0 + i1))) * (v44)) + ((((0 + i0))) // (v44))) * (v62))) + (v44))], 0))
            # v103 = ptr(arg1, _113)
            # v104 = ptr(v72, _118)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v72[((v54) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + ((((v91) + ((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) * (v43))) + ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44))), ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44)))) * (v48))) + (v51))))] = (T.if_then_else((v90), arg1[((((((v91) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v92)) + ((((((0 + i1))) * (v44)) + ((((0 + i0))) // (v44))) * (v62))) + (v51))], 0))
            # v105 = ptr(arg1, _121)
            # v106 = ptr(v72, _126)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v72[((v54) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + ((((v91) + ((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) * (v43))) + ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44))), ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44)))) * (v48))) + (v52))))] = (T.if_then_else((v90), arg1[((((((v91) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v92)) + ((((((0 + i1))) * (v44)) + ((((0 + i0))) // (v44))) * (v62))) + (v52))], 0))
            # v107 = ptr(arg1, _129)
            # v108 = ptr(v72, _134)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v72[((v54) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + ((((v91) + ((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) * (v43))) + ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44))), ((T.if_then_else(((T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)) < (v54)), ((v45) - (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))), (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32)))) // (v44)))) * (v48))) + (v53))))] = (T.if_then_else((v90), arg1[((((((v91) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v92)) + ((((((0 + i1))) * (v44)) + ((((0 + i0))) // (v44))) * (v62))) + (v53))], 0))
            # v109 = ptr(arg0, _143)
            # v110 = ptr(v75, _150)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v91)))] = (T.if_then_else((v90), arg0[((v91) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63)))], 0))
            # v111 = ptr(arg0, _152)
            v112 = v91 + v55
            # v113 = ptr(v75, _158)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v112)))] = (T.if_then_else((v90), arg0[(((v91) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v55))], 0))
            # v114 = ptr(arg0, _160)
            v115 = v91 + v49
            # v116 = ptr(v75, _166)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v115)))] = (T.if_then_else((v90), arg0[(((v91) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v49))], 0))
            # v117 = ptr(arg0, _168)
            v118 = v91 + v50
            # v119 = ptr(v75, _174)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v118)))] = (T.if_then_else((v90), arg0[(((v91) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v50))], 0))
            # v120 = ptr(arg0, _176)
            v121 = v91 + v44
            # v122 = ptr(v75, _182)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v121)))] = (T.if_then_else((v90), arg0[(((v91) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v44))], 0))
            # v123 = ptr(arg0, _184)
            v124 = v91 + v51
            # v125 = ptr(v75, _190)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v124)))] = (T.if_then_else((v90), arg0[(((v91) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v51))], 0))
            # v126 = ptr(arg0, _192)
            v127 = v91 + v52
            # v128 = ptr(v75, _198)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v127)))] = (T.if_then_else((v90), arg0[(((v91) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v52))], 0))
            # v129 = ptr(arg0, _200)
            v130 = v91 + v53
            # v131 = ptr(v75, _206)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v130)))] = (T.if_then_else((v90), arg0[(((v91) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v53))], 0))
        for v132 in T.serial(0, 32):
            # v133 = ptr(v75, _62)
            v134 = v132 * v12
            # v135 = ptr(v71, _72)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v71[((v54) + ((v134) + ((((0 + i0))) + ((((0 + i1))) * (v10)))))] = (T.if_then_else((v90), v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v132)))], 0))
        for v136 in T.serial(1, v70):
            v137 = T.cast(v136, T.int32)
            v138 = v137 + v42
            v139 = v138 & v26
            v140 = v137 & v26
            v141 = T.cast(v139, T.int32)
            for v142 in T.serial(0, 32):
                v143 = v142 * v12
                v144 = v141 * v11
                # v145 = ptr(v71, _132)
                # v146 = ptr(v76, _141)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v54)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast(((T.cast((((0 + i1))), T.int32)) * (v23)), T.int32))))], 0))
                # v147 = ptr(v71, _144)
                # v148 = ptr(v76, _149)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v55)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v26)), T.int32))))], 0))
                # v149 = ptr(v71, _152)
                # v150 = ptr(v76, _157)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v49)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v29)), T.int32))))], 0))
                # v151 = ptr(v71, _160)
                # v152 = ptr(v76, _165)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v50)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v30)), T.int32))))], 0))
                # v153 = ptr(v71, _168)
                # v154 = ptr(v76, _172)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v44)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v27)), T.int32))))], 0))
                # v155 = ptr(v71, _175)
                # v156 = ptr(v76, _180)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v51)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v31)), T.int32))))], 0))
                # v157 = ptr(v71, _183)
                # v158 = ptr(v76, _188)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v52)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v32)), T.int32))))], 0))
                # v159 = ptr(v71, _191)
                # v160 = ptr(v76, _196)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v53)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v33)), T.int32))))], 0))
                # v161 = ptr(v71, _199)
                # v162 = ptr(v76, _204)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v22)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v24)), T.int32))))], 0))
                # v163 = ptr(v71, _207)
                # v164 = ptr(v76, _212)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v21)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v40)), T.int32))))], 0))
                # v165 = ptr(v71, _215)
                # v166 = ptr(v76, _220)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v20)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v39)), T.int32))))], 0))
                # v167 = ptr(v71, _223)
                # v168 = ptr(v76, _228)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v19)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v38)), T.int32))))], 0))
                # v169 = ptr(v71, _231)
                # v170 = ptr(v76, _236)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v18)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v37)), T.int32))))], 0))
                # v171 = ptr(v71, _239)
                # v172 = ptr(v76, _244)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v17)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v36)), T.int32))))], 0))
                # v173 = ptr(v71, _247)
                # v174 = ptr(v76, _252)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v16)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v35)), T.int32))))], 0))
                # v175 = ptr(v71, _255)
                # v176 = ptr(v76, _260)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v15)))] = (T.if_then_else((v90), v71[((v144) + ((v143) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (v34)), T.int32))))], 0))
                # v177 = ptr(v72, _263)
                # v178 = ptr(v77, _270)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v54)))] = (T.if_then_else((v90), v72[((v144) + ((v143) + (T.cast(((T.cast((((0 + i0))), T.int32)) * (v24)), T.int32))))], 0))
                # v179 = ptr(v72, _273)
                # v180 = ptr(v77, _277)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v55)))] = (T.if_then_else((v90), v72[((v144) + ((v143) + (T.cast((((T.cast((((0 + i0))), T.int32)) * (v24)) + (v26)), T.int32))))], 0))
                # v181 = ptr(v72, _280)
                # v182 = ptr(v77, _284)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v49)))] = (T.if_then_else((v90), v72[((v144) + ((v143) + (T.cast((((T.cast((((0 + i0))), T.int32)) * (v24)) + (v29)), T.int32))))], 0))
                # v183 = ptr(v72, _287)
                # v184 = ptr(v77, _291)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v50)))] = (T.if_then_else((v90), v72[((v144) + ((v143) + (T.cast((((T.cast((((0 + i0))), T.int32)) * (v24)) + (v30)), T.int32))))], 0))
                # v185 = ptr(v72, _294)
                # v186 = ptr(v77, _298)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v44)))] = (T.if_then_else((v90), v72[((v144) + ((v143) + (T.cast((((T.cast((((0 + i0))), T.int32)) * (v24)) + (v27)), T.int32))))], 0))
                # v187 = ptr(v72, _301)
                # v188 = ptr(v77, _305)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v51)))] = (T.if_then_else((v90), v72[((v144) + ((v143) + (T.cast((((T.cast((((0 + i0))), T.int32)) * (v24)) + (v31)), T.int32))))], 0))
                # v189 = ptr(v72, _308)
                # v190 = ptr(v77, _312)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v52)))] = (T.if_then_else((v90), v72[((v144) + ((v143) + (T.cast((((T.cast((((0 + i0))), T.int32)) * (v24)) + (v32)), T.int32))))], 0))
                # v191 = ptr(v72, _315)
                # v192 = ptr(v77, _319)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v53)))] = (T.if_then_else((v90), v72[((v144) + ((v143) + (T.cast((((T.cast((((0 + i0))), T.int32)) * (v24)) + (v33)), T.int32))))], 0))
                for v193 in T.serial(0, 16):
                    for v194 in T.serial(0, 8):
                        # v195 = ptr(v76, _323)
                        # v196 = ptr(v77, _328)
                        v197 = v193 * v22
                        v198 = v197 + v194
                        # v199 = ptr(v74, _338)
                        for i0, i1 in T.Parallel(16, 8):
                            if (v90):
                                v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v198)))] = (((T.cast((T.if_then_else((v90), v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v193)))], 0)), T.float32)) * (T.cast((T.if_then_else((v90), v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v194)))], 0)), T.float32))) + (T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v198)))], 0)))
            v200 = T.cast(v140, T.int32)
            for v201 in T.serial(0, 32, 8):
                v202 = T.cast(v201, T.int32)
                v203 = v58 * v14
                v204 = v136 * v43
                # v205 = ptr(arg1, _147)
                v206 = v200 * v11
                # v207 = ptr(v72, _156)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v72[((v206) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (T.cast(((((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v28)) + (v202)), T.int32))))] = (T.if_then_else((v90), arg1[(((((v201) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v203)) + ((((v204) + ((((0 + i1))) * (v44))) + ((((0 + i0))) // (v44))) * (v62)))], 0))
                # v208 = ptr(arg1, _161)
                # v209 = ptr(v72, _165)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v72[((v206) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v28)) + (v202)) + (v26)), T.int32))))] = (T.if_then_else((v90), arg1[((((((v201) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v203)) + ((((v204) + ((((0 + i1))) * (v44))) + ((((0 + i0))) // (v44))) * (v62))) + (v55))], 0))
                # v210 = ptr(arg1, _170)
                # v211 = ptr(v72, _174)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v72[((v206) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v28)) + (v202)) + (v29)), T.int32))))] = (T.if_then_else((v90), arg1[((((((v201) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v203)) + ((((v204) + ((((0 + i1))) * (v44))) + ((((0 + i0))) // (v44))) * (v62))) + (v49))], 0))
                # v212 = ptr(arg1, _179)
                # v213 = ptr(v72, _183)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v72[((v206) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v28)) + (v202)) + (v30)), T.int32))))] = (T.if_then_else((v90), arg1[((((((v201) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v203)) + ((((v204) + ((((0 + i1))) * (v44))) + ((((0 + i0))) // (v44))) * (v62))) + (v50))], 0))
                # v214 = ptr(arg1, _187)
                # v215 = ptr(v72, _191)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v72[((v206) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v28)) + (v202)) + (v27)), T.int32))))] = (T.if_then_else((v90), arg1[((((((v201) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v203)) + ((((v204) + ((((0 + i1))) * (v44))) + ((((0 + i0))) // (v44))) * (v62))) + (v44))], 0))
                # v216 = ptr(arg1, _196)
                # v217 = ptr(v72, _200)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v72[((v206) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v28)) + (v202)) + (v31)), T.int32))))] = (T.if_then_else((v90), arg1[((((((v201) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v203)) + ((((v204) + ((((0 + i1))) * (v44))) + ((((0 + i0))) // (v44))) * (v62))) + (v51))], 0))
                # v218 = ptr(arg1, _205)
                # v219 = ptr(v72, _209)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v72[((v206) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v28)) + (v202)) + (v32)), T.int32))))] = (T.if_then_else((v90), arg1[((((((v201) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v203)) + ((((v204) + ((((0 + i1))) * (v44))) + ((((0 + i0))) // (v44))) * (v62))) + (v52))], 0))
                # v220 = ptr(arg1, _214)
                # v221 = ptr(v72, _218)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v72[((v206) + (((T.cast(((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) // (v27)), T.int32)) * (v12)) + (T.cast((((((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))) % (v27)) * (v28)) + (v202)) + (v33)), T.int32))))] = (T.if_then_else((v90), arg1[((((((v201) + ((((0 + i0))) * (v43))) + (((((0 + i0))) // (v44)) * (v48))) + (v203)) + ((((v204) + ((((0 + i1))) * (v44))) + ((((0 + i0))) // (v44))) * (v62))) + (v53))], 0))
                v222 = v201 + v204
                # v223 = ptr(arg0, _229)
                # v224 = ptr(v75, _236)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v201)))] = (T.if_then_else((v90), arg0[((v222) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63)))], 0))
                # v225 = ptr(arg0, _238)
                v226 = v201 + v55
                # v227 = ptr(v75, _244)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v226)))] = (T.if_then_else((v90), arg0[(((v222) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v55))], 0))
                # v228 = ptr(arg0, _246)
                v229 = v201 + v49
                # v230 = ptr(v75, _252)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v229)))] = (T.if_then_else((v90), arg0[(((v222) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v49))], 0))
                # v231 = ptr(arg0, _254)
                v232 = v201 + v50
                # v233 = ptr(v75, _260)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v232)))] = (T.if_then_else((v90), arg0[(((v222) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v50))], 0))
                # v234 = ptr(arg0, _262)
                v235 = v201 + v44
                # v236 = ptr(v75, _268)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v235)))] = (T.if_then_else((v90), arg0[(((v222) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v44))], 0))
                # v237 = ptr(arg0, _270)
                v238 = v201 + v51
                # v239 = ptr(v75, _276)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v238)))] = (T.if_then_else((v90), arg0[(((v222) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v51))], 0))
                # v240 = ptr(arg0, _278)
                v241 = v201 + v52
                # v242 = ptr(v75, _284)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v241)))] = (T.if_then_else((v90), arg0[(((v222) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v52))], 0))
                # v243 = ptr(arg0, _286)
                v244 = v201 + v53
                # v245 = ptr(v75, _292)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v244)))] = (T.if_then_else((v90), arg0[(((v222) + ((((((0 + i0))) + ((((0 + i1))) * (v10))) + (v83)) * (v63))) + (v53))], 0))
            for v246 in T.serial(0, 32):
                # v247 = ptr(v75, _132)
                v248 = v246 * v12
                v249 = v200 * v11
                # v250 = ptr(v71, _141)
                for i0, i1 in T.Parallel(16, 8):
                    if (v90):
                        v71[((v249) + ((v248) + (T.cast((((T.cast((((0 + i1))), T.int32)) * (v23)) + (T.cast((((0 + i0))), T.int32))), T.int32))))] = (T.if_then_else((v90), v75[(((((0 + i0))) * (v9)) + (((((0 + i1))) * (v43)) + (v246)))], 0))
        for v251 in T.serial(0, 32):
            v252 = v251 * v12
            # v253 = ptr(v71, _63)
            # v254 = ptr(v76, _70)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v54)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + ((((0 + i1))) * (v10))))], 0))
            # v255 = ptr(v71, _75)
            # v256 = ptr(v76, _78)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v55)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v55))))], 0))
            # v257 = ptr(v71, _83)
            # v258 = ptr(v76, _86)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v49)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v49))))], 0))
            # v259 = ptr(v71, _91)
            # v260 = ptr(v76, _94)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v50)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v50))))], 0))
            # v261 = ptr(v71, _98)
            # v262 = ptr(v76, _101)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v44)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v44))))], 0))
            # v263 = ptr(v71, _106)
            # v264 = ptr(v76, _109)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v51)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v51))))], 0))
            # v265 = ptr(v71, _114)
            # v266 = ptr(v76, _117)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v52)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v52))))], 0))
            # v267 = ptr(v71, _122)
            # v268 = ptr(v76, _125)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v53)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v53))))], 0))
            # v269 = ptr(v71, _130)
            # v270 = ptr(v76, _133)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v22)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v22))))], 0))
            # v271 = ptr(v71, _138)
            # v272 = ptr(v76, _141)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v21)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v21))))], 0))
            # v273 = ptr(v71, _146)
            # v274 = ptr(v76, _149)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v20)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v20))))], 0))
            # v275 = ptr(v71, _154)
            # v276 = ptr(v76, _157)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v19)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v19))))], 0))
            # v277 = ptr(v71, _162)
            # v278 = ptr(v76, _165)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v18)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v18))))], 0))
            # v279 = ptr(v71, _170)
            # v280 = ptr(v76, _173)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v17)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v17))))], 0))
            # v281 = ptr(v71, _178)
            # v282 = ptr(v76, _181)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v16)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v16))))], 0))
            # v283 = ptr(v71, _186)
            # v284 = ptr(v76, _189)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v15)))] = (T.if_then_else((v90), v71[((v11) + ((v252) + (((((0 + i1))) * (v10)) + (v15))))], 0))
            # v285 = ptr(v72, _193)
            # v286 = ptr(v77, _200)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v54)))] = (T.if_then_else((v90), v72[((v11) + ((v252) + ((((0 + i0))) * (v22))))], 0))
            # v287 = ptr(v72, _204)
            # v288 = ptr(v77, _208)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v55)))] = (T.if_then_else((v90), v72[((v11) + ((v252) + (((((0 + i0))) * (v22)) + (v55))))], 0))
            # v289 = ptr(v72, _212)
            # v290 = ptr(v77, _216)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v49)))] = (T.if_then_else((v90), v72[((v11) + ((v252) + (((((0 + i0))) * (v22)) + (v49))))], 0))
            # v291 = ptr(v72, _220)
            # v292 = ptr(v77, _224)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v50)))] = (T.if_then_else((v90), v72[((v11) + ((v252) + (((((0 + i0))) * (v22)) + (v50))))], 0))
            # v293 = ptr(v72, _228)
            # v294 = ptr(v77, _232)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v44)))] = (T.if_then_else((v90), v72[((v11) + ((v252) + (((((0 + i0))) * (v22)) + (v44))))], 0))
            # v295 = ptr(v72, _236)
            # v296 = ptr(v77, _240)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v51)))] = (T.if_then_else((v90), v72[((v11) + ((v252) + (((((0 + i0))) * (v22)) + (v51))))], 0))
            # v297 = ptr(v72, _244)
            # v298 = ptr(v77, _248)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v52)))] = (T.if_then_else((v90), v72[((v11) + ((v252) + (((((0 + i0))) * (v22)) + (v52))))], 0))
            # v299 = ptr(v72, _252)
            # v300 = ptr(v77, _256)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v53)))] = (T.if_then_else((v90), v72[((v11) + ((v252) + (((((0 + i0))) * (v22)) + (v53))))], 0))
            for v301 in T.serial(0, 16):
                for v302 in T.serial(0, 8):
                    # v303 = ptr(v76, _260)
                    # v304 = ptr(v77, _265)
                    v305 = v301 * v22
                    v306 = v305 + v302
                    # v307 = ptr(v74, _275)
                    for i0, i1 in T.Parallel(16, 8):
                        if (v90):
                            v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v306)))] = (((T.cast((T.if_then_else((v90), v76[(((((0 + i0))) * (v14)) + (((((0 + i1))) * (v10)) + (v301)))], 0)), T.float32)) * (T.cast((T.if_then_else((v90), v77[(((((0 + i0))) * (v8)) + (((((0 + i1))) * (v22)) + (v302)))], 0)), T.float32))) + (T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v306)))], 0)))
        for v308 in T.serial(0, 16):
            v309 = v308 * v22
            # v310 = ptr(v74, _64)
            v311 = v58 * v14
            # v312 = ptr(arg2, _82)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    arg2[((((((0 + i0))) * (v22)) + (v311)) + ((((v308) + ((((0 + i1))) * (v10))) + (v83)) * (v62)))] = (T.cast((T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v309)))], 0)), T.float16))
            v313 = v309 + v55
            # v314 = ptr(v74, _87)
            # v315 = ptr(arg2, _92)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    arg2[(((((((0 + i0))) * (v22)) + (v311)) + ((((v308) + ((((0 + i1))) * (v10))) + (v83)) * (v62))) + (v55))] = (T.cast((T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v313)))], 0)), T.float16))
            v316 = v309 + v49
            # v317 = ptr(v74, _97)
            # v318 = ptr(arg2, _102)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    arg2[(((((((0 + i0))) * (v22)) + (v311)) + ((((v308) + ((((0 + i1))) * (v10))) + (v83)) * (v62))) + (v49))] = (T.cast((T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v316)))], 0)), T.float16))
            v319 = v309 + v50
            # v320 = ptr(v74, _107)
            # v321 = ptr(arg2, _112)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    arg2[(((((((0 + i0))) * (v22)) + (v311)) + ((((v308) + ((((0 + i1))) * (v10))) + (v83)) * (v62))) + (v50))] = (T.cast((T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v319)))], 0)), T.float16))
            v322 = v309 + v44
            # v323 = ptr(v74, _117)
            # v324 = ptr(arg2, _121)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    arg2[(((((((0 + i0))) * (v22)) + (v311)) + ((((v308) + ((((0 + i1))) * (v10))) + (v83)) * (v62))) + (v44))] = (T.cast((T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v322)))], 0)), T.float16))
            v325 = v309 + v51
            # v326 = ptr(v74, _126)
            # v327 = ptr(arg2, _131)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    arg2[(((((((0 + i0))) * (v22)) + (v311)) + ((((v308) + ((((0 + i1))) * (v10))) + (v83)) * (v62))) + (v51))] = (T.cast((T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v325)))], 0)), T.float16))
            v328 = v309 + v52
            # v329 = ptr(v74, _136)
            # v330 = ptr(arg2, _141)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    arg2[(((((((0 + i0))) * (v22)) + (v311)) + ((((v308) + ((((0 + i1))) * (v10))) + (v83)) * (v62))) + (v52))] = (T.cast((T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v328)))], 0)), T.float16))
            v331 = v309 + v53
            # v332 = ptr(v74, _146)
            # v333 = ptr(arg2, _151)
            for i0, i1 in T.Parallel(16, 8):
                if (v90):
                    arg2[(((((((0 + i0))) * (v22)) + (v311)) + ((((v308) + ((((0 + i1))) * (v10))) + (v83)) * (v62))) + (v53))] = (T.cast((T.if_then_else((v90), v74[(((((0 + i0))) * (v13)) + (((((0 + i1))) * (v14)) + (v331)))], 0)), T.float16))

_compiled_launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf = None
def run(*args):
    global _compiled_launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf
    if _compiled_launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf is None:
        _compiled_launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf = tilelang.compile(launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf(*args)

