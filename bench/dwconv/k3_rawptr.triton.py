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
def launch_hecbench_master_dwconv_k3_rawptr_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, BLOCK: tl.constexpr):
    v0 = 8
    v1 = 7
    v2 = 6
    v3 = 5
    v4 = 4
    v5 = 3
    v6 = 2
    v7 = 1
    v8 = 9
    v9 = 0
    v10 = -1
    v11 = 256
    v12 = 1
    v13 = 0
    v14 = 1.0
    v15 = 0.0
    v16 = -1
    v17 = 256
    v18 = tl.program_id(0)
    v19 = v18
    v20 = arg5
    v21 = arg6
    v22 = arg7
    v23 = arg4 * arg5
    v24 = v23 * arg6
    v25 = v24 * arg7
    v26 = v25
    v27 = arg6 + v16
    v28 = arg7 + v16
    v29 = v18 * v17
    v30 = tl.arange(0, 256)
    v31 = v30
    v32 = tl.full((256,), v29, tl.int32)
    v33 = v32 + v31
    v34 = tl.full((256,), arg7, tl.int32)
    v35 = v33 // v34
    v36 = tl.full((256,), arg6, tl.int32)
    v37 = v35 // v36
    v38 = v37 * v36
    v39 = v35 - v38
    v40 = tl.full((256,), v16, tl.int32)
    v41 = v39 + v40
    v42 = tl.full((256,), v13, tl.int32)
    v43 = v41 < v42
    v44 = tl.where(v43, v42, v41)
    v45 = v44 * v34
    v46 = v45
    v47 = v39 * v34
    v48 = v47
    v49 = tl.full((256,), v12, tl.int32)
    v50 = v39 + v49
    v51 = v50 < v36
    v52 = tl.full((256,), v27, tl.int32)
    v53 = tl.where(v51, v50, v52)
    v54 = v53 * v34
    v55 = v54
    v56 = v38 * v34
    v57 = v56
    v58 = v35 * v34
    v59 = v33 - v58
    v60 = v59
    v61 = v59 + v40
    v62 = v61 < v42
    v63 = tl.where(v62, v42, v61)
    v64 = v63
    v65 = v59 + v49
    v66 = v65 < v34
    v67 = tl.full((256,), v28, tl.int32)
    v68 = tl.where(v66, v65, v67)
    v69 = v68
    v70 = v19 * v11
    v71 = tl.full((256,), v70, tl.int32)
    v72 = v30 + v71
    v73 = tl.full((256,), v26, tl.int32)
    v74 = v72 < v73
    v75 = tl.full((256,), v22, tl.int32)
    v76 = v72 // v75
    v77 = tl.full((256,), v21, tl.int32)
    v78 = v76 // v77
    v79 = tl.full((256,), v20, tl.int32)
    v80 = v78 % v79
    v81 = arg2 + v80
    v82 = tl.load(v81, mask=v74)
    v83 = v41 >= v42
    v84 = v76 % v77
    v85 = tl.full((256,), v10, tl.int32)
    v86 = v84 + v85
    v87 = tl.full((256,), v9, tl.int32)
    v88 = v86 >= v87
    v89 = v61 >= v42
    v90 = tl.full((256,), v14, tl.float32)
    v91 = tl.full((256,), v15, tl.float32)
    v92 = tl.where(v89, v90, v91)
    v93 = tl.where(v88, v92, v91)
    v94 = tl.full((256,), v8, tl.int32)
    v95 = v80 * v94
    v96 = arg1 + v95
    v97 = tl.load(v96, mask=v74)
    v98 = v93 * v97
    v99 = v57 + v46
    v100 = v99 + v64
    v101 = arg0 + v100
    v102 = tl.load(v101, mask=v74)
    v103 = v98 * v102
    v104 = v82 + v103
    v105 = tl.where(v83, v90, v91)
    v106 = tl.full((256,), v7, tl.int32)
    v107 = v95 + v106
    v108 = arg1 + v107
    v109 = tl.load(v108, mask=v74)
    v110 = v105 * v109
    v111 = v99 + v60
    v112 = arg0 + v111
    v113 = tl.load(v112, mask=v74)
    v114 = v110 * v113
    v115 = v104 + v114
    v116 = tl.where(v66, v90, v91)
    v117 = tl.where(v88, v116, v91)
    v118 = tl.full((256,), v6, tl.int32)
    v119 = v95 + v118
    v120 = arg1 + v119
    v121 = tl.load(v120, mask=v74)
    v122 = v117 * v121
    v123 = v99 + v69
    v124 = arg0 + v123
    v125 = tl.load(v124, mask=v74)
    v126 = v122 * v125
    v127 = v115 + v126
    v128 = tl.full((256,), v5, tl.int32)
    v129 = v95 + v128
    v130 = arg1 + v129
    v131 = tl.load(v130, mask=v74)
    v132 = v92 * v131
    v133 = v57 + v48
    v134 = v133 + v64
    v135 = arg0 + v134
    v136 = tl.load(v135, mask=v74)
    v137 = v132 * v136
    v138 = v127 + v137
    v139 = tl.full((256,), v4, tl.int32)
    v140 = v95 + v139
    v141 = arg1 + v140
    v142 = tl.load(v141, mask=v74)
    v143 = v72 % v75
    v144 = v84 * v75
    v145 = v143 + v144
    v146 = v78 * v77
    v147 = v146 * v75
    v148 = v145 + v147
    v149 = arg0 + v148
    v150 = tl.load(v149, mask=v74)
    v151 = v142 * v150
    v152 = v138 + v151
    v153 = tl.full((256,), v3, tl.int32)
    v154 = v95 + v153
    v155 = arg1 + v154
    v156 = tl.load(v155, mask=v74)
    v157 = v116 * v156
    v158 = v133 + v69
    v159 = arg0 + v158
    v160 = tl.load(v159, mask=v74)
    v161 = v157 * v160
    v162 = v152 + v161
    v163 = tl.where(v51, v92, v91)
    v164 = tl.full((256,), v2, tl.int32)
    v165 = v95 + v164
    v166 = arg1 + v165
    v167 = tl.load(v166, mask=v74)
    v168 = v163 * v167
    v169 = v57 + v55
    v170 = v169 + v64
    v171 = arg0 + v170
    v172 = tl.load(v171, mask=v74)
    v173 = v168 * v172
    v174 = v162 + v173
    v175 = tl.where(v51, v90, v91)
    v176 = tl.full((256,), v1, tl.int32)
    v177 = v95 + v176
    v178 = arg1 + v177
    v179 = tl.load(v178, mask=v74)
    v180 = v175 * v179
    v181 = v169 + v60
    v182 = arg0 + v181
    v183 = tl.load(v182, mask=v74)
    v184 = v180 * v183
    v185 = v174 + v184
    v186 = tl.where(v51, v116, v91)
    v187 = tl.full((256,), v0, tl.int32)
    v188 = v95 + v187
    v189 = arg1 + v188
    v190 = tl.load(v189, mask=v74)
    v191 = v186 * v190
    v192 = v169 + v69
    v193 = arg0 + v192
    v194 = tl.load(v193, mask=v74)
    v195 = v191 * v194
    v196 = v185 + v195
    v197 = arg3 + v72
    tl.store(v197, v196, mask=v74)

def launch_hecbench_master_dwconv_k3_rawptr_f32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7):
    v0 = 255
    v1 = 256
    v2 = arg4 * arg5
    v3 = v2 * arg6
    v4 = v3 * arg7
    v5 = v4 + v0
    v6 = v5 // v1
    v7 = int(v6)
    grid = (v7,)
    launch_hecbench_master_dwconv_k3_rawptr_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, BLOCK=128)

