import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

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
    v9 = 256
    v10 = 1
    v11 = 0
    v12 = 1.0
    v13 = 0.0
    v14 = -1
    v15 = 256
    v16 = tl.program_id(0)
    v17 = v16
    v18 = arg5
    v19 = arg6
    v20 = arg7
    v21 = arg4 * arg5
    v22 = v21 * arg6
    v23 = v22 * arg7
    v24 = v23
    v25 = arg6 + v14
    v26 = arg7 + v14
    v27 = v16 * v15
    v28 = tl.arange(0, 256)
    v29 = v28
    v30 = tl.full((256,), v27, tl.int32)
    v31 = v30 + v29
    v32 = tl.full((256,), arg7, tl.int32)
    v33 = v31 // v32
    v34 = tl.full((256,), arg6, tl.int32)
    v35 = v33 // v34
    v36 = v35 * v34
    v37 = v33 - v36
    v38 = tl.full((256,), v14, tl.int32)
    v39 = v37 + v38
    v40 = tl.full((256,), v11, tl.int32)
    v41 = v39 < v40
    v42 = tl.where(v41, v40, v39)
    v43 = v42 * v32
    v44 = v43
    v45 = v37 * v32
    v46 = v45
    v47 = tl.full((256,), v10, tl.int32)
    v48 = v37 + v47
    v49 = v48 < v34
    v50 = tl.full((256,), v25, tl.int32)
    v51 = tl.where(v49, v48, v50)
    v52 = v51 * v32
    v53 = v52
    v54 = v36 * v32
    v55 = v54
    v56 = v33 * v32
    v57 = v31 - v56
    v58 = v57
    v59 = v57 + v38
    v60 = v59 < v40
    v61 = tl.where(v60, v40, v59)
    v62 = v61
    v63 = v57 + v47
    v64 = v63 < v32
    v65 = tl.full((256,), v26, tl.int32)
    v66 = tl.where(v64, v63, v65)
    v67 = v66
    v68 = tl.full((256,), v24, tl.int32)
    v69 = tl.full((256,), v17, tl.int32)
    mask0 = -v28 - v69 * 256 + v68 - 1 >= 0
    v70 = v17 * v9
    v71 = tl.full((256,), v70, tl.int32)
    v72 = v28 + v71
    v73 = tl.full((256,), v20, tl.int32)
    v74 = v72 // v73
    v75 = tl.full((256,), v19, tl.int32)
    v76 = v74 // v75
    v77 = tl.full((256,), v18, tl.int32)
    v78 = v76 % v77
    v79 = arg2 + v78
    v80 = tl.load(v79, mask=mask0)
    v81 = v39 >= v40
    mask1 = ((v28 + v69 * 256) // v73) % v75 - 1 >= 0
    v82 = v59 >= v40
    v83 = tl.full((256,), v12, tl.float32)
    v84 = tl.full((256,), v13, tl.float32)
    v85 = tl.where(v82, v83, v84)
    v86 = tl.where(mask1, v85, v84)
    v87 = tl.full((256,), v8, tl.int32)
    v88 = v78 * v87
    v89 = arg1 + v88
    v90 = tl.load(v89, mask=mask0)
    v91 = v86 * v90
    v92 = v55 + v44
    v93 = v92 + v62
    v94 = arg0 + v93
    v95 = tl.load(v94, mask=mask0)
    v96 = v91 * v95
    v97 = v80 + v96
    v98 = tl.where(v81, v83, v84)
    v99 = tl.full((256,), v7, tl.int32)
    v100 = v88 + v99
    v101 = arg1 + v100
    v102 = tl.load(v101, mask=mask0)
    v103 = v98 * v102
    v104 = v92 + v58
    v105 = arg0 + v104
    v106 = tl.load(v105, mask=mask0)
    v107 = v103 * v106
    v108 = v97 + v107
    v109 = tl.where(v64, v83, v84)
    v110 = tl.where(mask1, v109, v84)
    v111 = tl.full((256,), v6, tl.int32)
    v112 = v88 + v111
    v113 = arg1 + v112
    v114 = tl.load(v113, mask=mask0)
    v115 = v110 * v114
    v116 = v92 + v67
    v117 = arg0 + v116
    v118 = tl.load(v117, mask=mask0)
    v119 = v115 * v118
    v120 = v108 + v119
    v121 = tl.full((256,), v5, tl.int32)
    v122 = v88 + v121
    v123 = arg1 + v122
    v124 = tl.load(v123, mask=mask0)
    v125 = v85 * v124
    v126 = v55 + v46
    v127 = v126 + v62
    v128 = arg0 + v127
    v129 = tl.load(v128, mask=mask0)
    v130 = v125 * v129
    v131 = v120 + v130
    v132 = tl.full((256,), v4, tl.int32)
    v133 = v88 + v132
    v134 = arg1 + v133
    v135 = tl.load(v134, mask=mask0)
    v136 = v72 % v73
    v137 = v74 % v75
    v138 = v137 * v73
    v139 = v136 + v138
    v140 = v76 * v75
    v141 = v140 * v73
    v142 = v139 + v141
    v143 = arg0 + v142
    v144 = tl.load(v143, mask=mask0)
    v145 = v135 * v144
    v146 = v131 + v145
    v147 = tl.full((256,), v3, tl.int32)
    v148 = v88 + v147
    v149 = arg1 + v148
    v150 = tl.load(v149, mask=mask0)
    v151 = v109 * v150
    v152 = v126 + v67
    v153 = arg0 + v152
    v154 = tl.load(v153, mask=mask0)
    v155 = v151 * v154
    v156 = v146 + v155
    v157 = tl.where(v49, v85, v84)
    v158 = tl.full((256,), v2, tl.int32)
    v159 = v88 + v158
    v160 = arg1 + v159
    v161 = tl.load(v160, mask=mask0)
    v162 = v157 * v161
    v163 = v55 + v53
    v164 = v163 + v62
    v165 = arg0 + v164
    v166 = tl.load(v165, mask=mask0)
    v167 = v162 * v166
    v168 = v156 + v167
    v169 = tl.where(v49, v83, v84)
    v170 = tl.full((256,), v1, tl.int32)
    v171 = v88 + v170
    v172 = arg1 + v171
    v173 = tl.load(v172, mask=mask0)
    v174 = v169 * v173
    v175 = v163 + v58
    v176 = arg0 + v175
    v177 = tl.load(v176, mask=mask0)
    v178 = v174 * v177
    v179 = v168 + v178
    v180 = tl.where(v49, v109, v84)
    v181 = tl.full((256,), v0, tl.int32)
    v182 = v88 + v181
    v183 = arg1 + v182
    v184 = tl.load(v183, mask=mask0)
    v185 = v180 * v184
    v186 = v163 + v67
    v187 = arg0 + v186
    v188 = tl.load(v187, mask=mask0)
    v189 = v185 * v188
    v190 = v179 + v189
    v191 = arg3 + v72
    tl.store(v191, v190, mask=mask0)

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

