import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=8, num_stages=3),
        triton.Config({}, num_warps=4, num_stages=4),
        triton.Config({}, num_warps=8, num_stages=4),
    ],
    key=[],
    restore_value=["arg3"],
)
@triton.jit
def launch_hecbench_master_pool_avgpool2d_grad_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, BLOCK: tl.constexpr):
    v0 = 0
    v1 = 3
    v2 = -256
    v3 = 256
    v4 = -1
    v5 = 256
    v6 = 255
    v7 = 1
    v8 = 1
    v9 = 11
    v10 = 0
    v11 = 4
    v12 = 0.0
    v13 = 1.0
    v14 = 10
    v15 = -1
    v16 = -10
    v17 = tl.program_id(0)
    v18 = v17
    v19 = arg4 * arg5
    v20 = v19 * arg6
    v21 = v20 * arg7
    v22 = v21
    v23 = v21 + v6
    v24 = v23 // v5
    v25 = v24
    v26 = v24 * v5
    v27 = v26
    v28 = 0.0
    v29 = v17 * v5
    v30 = tl.arange(0, 256)
    v31 = tl.full((256,), v28, tl.float32)
    v32 = v30
    v33 = tl.full((256,), v29, tl.int32)
    v34 = v33 + v32
    v35 = v34
    v37 = v31
    for v36 in range(0, 1):
        v38 = tl.full((256,), v4, tl.int32)
        v39 = v30 * v38
        v40 = v25 * v3
        v41 = tl.full((256,), v40, tl.int32)
        v42 = v39 + v41
        v43 = tl.full((256,), v22, tl.int32)
        v44 = v42 + v43
        v45 = v18 * v2
        v46 = tl.full((256,), v45, tl.int32)
        v47 = v44 + v46
        v48 = v47 + v38
        v49 = v48 // v41
        v50 = tl.full((256,), v36, tl.int32)
        v51 = v50 < v49
        v52 = v36 * v27
        v53 = tl.full((256,), v52, tl.int32)
        v54 = v35 + v53
        v55 = v54
        v56 = tl.full((256,), arg7, tl.int32)
        v57 = v55 % v56
        v58 = tl.full((256,), v8, tl.int32)
        v59 = v57 + v58
        v60 = v55 // v56
        v61 = tl.full((256,), arg6, tl.int32)
        v62 = v60 % v61
        v63 = v62 + v58
        v64 = v60 // v61
        v65 = tl.full((256,), arg5, tl.int32)
        v66 = v64 % v65
        v67 = v64 // v65
        v68 = tl.full((256,), v9, tl.int32)
        v69 = v63 < v68
        v70 = tl.full((256,), v16, tl.int32)
        v71 = v62 + v70
        v72 = tl.full((256,), v11, tl.int32)
        v73 = v71 // v72
        v74 = v73 + v58
        v75 = tl.full((256,), v10, tl.int32)
        v76 = tl.where(v69, v75, v74)
        v77 = v59 < v68
        v78 = v57 + v70
        v79 = v78 // v72
        v80 = v79 + v58
        v81 = tl.where(v77, v75, v80)
        v82 = v63 // v72
        v83 = v82 + v58
        v84 = tl.full((256,), arg8, tl.int32)
        v85 = tl.minimum(v83, v84)
        v86 = v59 // v72
        v87 = v86 + v58
        v88 = tl.full((256,), arg9, tl.int32)
        v89 = tl.minimum(v87, v88)
        v90 = tl.full((256,), v12, tl.float32)
        v91 = tl.where(v51, v90, v37)
        v92 = v67 * v84
        v93 = v92 * v88
        v94 = v93 * v65
        v95 = v66 * v84
        v96 = v95 * v88
        v97 = v94 + v96
        v98 = v97
        v99 = v85
        v100 = v76
        v101 = v89
        v102 = v81
        v104 = v91
        for v103 in range(v0, v1, v7):
            v105 = tl.full((256,), v103, tl.int32)
            v106 = v100 + v105
            v107 = v106 < v99
            v108 = v51 & v107
            v109 = v106
            v110 = v109 * v72
            v111 = tl.full((256,), v15, tl.int32)
            v112 = v110 + v111
            v113 = tl.full((256,), v14, tl.int32)
            v114 = v110 + v113
            v115 = v109 * v88
            v117 = v104
            for v116 in range(v0, v1, v7):
                v118 = tl.full((256,), v116, tl.int32)
                v119 = v102 + v118
                v120 = v119 < v101
                v121 = v108 & v120
                v122 = v119
                v123 = v122 * v72
                v124 = v123 + v111
                v125 = tl.minimum(v114, v61)
                v126 = v123 + v113
                v127 = tl.minimum(v126, v56)
                v128 = tl.maximum(v112, v75)
                v129 = tl.maximum(v124, v75)
                v130 = v125 - v128
                v131 = v127 - v129
                v132 = v130 * v131
                v133 = v115 + v122
                v134 = v133
                v135 = v134 + v98
                v136 = v132.to(tl.float32)
                v137 = tl.full((256,), v13, tl.float32)
                v138 = libdevice.fast_dividef(v137, v136)
                v139 = arg2 + v135
                v140 = tl.load(v139, mask=v121)
                v141 = v138 * v140
                v142 = v117 + v141
                v143 = tl.where(v121, v142, v117)
                v117 = v143
            v104 = v117
        v144 = v18 * v3
        v145 = tl.full((256,), v144, tl.int32)
        v146 = v30 + v145
        v147 = v36 * v40
        v148 = tl.full((256,), v147, tl.int32)
        v149 = v146 + v148
        v150 = arg3 + v149
        tl.store(v150, v104, mask=v51)
        v37 = v104

def launch_hecbench_master_pool_avgpool2d_grad_f32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9):
    v0 = 255
    v1 = 256
    v2 = arg4 * arg5
    v3 = v2 * arg6
    v4 = v3 * arg7
    v5 = v4 + v0
    v6 = v5 // v1
    v7 = int(v6)
    grid = (v7,)
    launch_hecbench_master_pool_avgpool2d_grad_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, BLOCK=128)

