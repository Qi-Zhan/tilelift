import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# unsupported host function: modulated_deformable_im2col_cuda

# unsupported host function: _Z10GET_BLOCKSi

# unsupported host function: modulated_deformable_col2im_cuda

# unsupported host function: modulated_deformable_col2im_coord_cuda

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=8, num_stages=3),
        triton.Config({}, num_warps=4, num_stages=4),
        triton.Config({}, num_warps=8, num_stages=4),
    ],
    key=[],
)
@triton.jit
def launch_hecbench_master_deformable_im2col_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15, arg16, arg17, arg18, arg19, arg20, BLOCK: tl.constexpr):
    v0 = 512
    v1 = 511
    v2 = 1
    v3 = 0
    v4 = -1.0
    v5 = 0.0
    v6 = 1
    v7 = 2
    v8 = -1
    v9 = 0
    v10 = 1.0
    v11 = tl.program_id(0)
    v12 = arg0 + v1
    v13 = v12 // v0
    v14 = arg6
    v15 = v13 * v0
    v16 = arg0
    v17 = v15
    v18 = arg7
    v19 = arg4.to(tl.float32)
    v20 = arg5.to(tl.float32)
    v21 = arg18 * arg19
    v22 = v21
    v23 = arg5 + v8
    v24 = arg4 + v8
    v25 = v11 * v0
    v26 = tl.arange(0, 512)
    v27 = v26
    v28 = tl.full((512,), v25, tl.int32)
    v29 = v28 + v27
    v30 = v29
    v31 = tl.full((512,), v3, tl.int32)
    v32 = v30 + v31
    v33 = tl.full((512,), v16, tl.int32)
    v34 = v32 < v33
    v35 = tl.full((512,), v17, tl.int32)
    v36 = v31 // v35
    v37 = v36 * v35
    v38 = v30 + v37
    v39 = v38
    v40 = tl.full((512,), arg19, tl.int32)
    v41 = v39 % v40
    v42 = v39 // v40
    v43 = tl.full((512,), arg18, tl.int32)
    v44 = v42 % v43
    v45 = v42 // v43
    v46 = tl.full((512,), arg16, tl.int32)
    v47 = v45 // v46
    v48 = tl.full((512,), arg15, tl.int32)
    v49 = v47 % v48
    v50 = v45 % v46
    v51 = tl.full((512,), arg6, tl.int32)
    v52 = v50 * v51
    v53 = tl.full((512,), arg7, tl.int32)
    v54 = v52 * v53
    v55 = tl.full((512,), arg14, tl.int32)
    v56 = v50 // v55
    v57 = tl.full((512,), arg10, tl.int32)
    v58 = v44 * v57
    v59 = tl.full((512,), arg8, tl.int32)
    v60 = v58 - v59
    v61 = tl.full((512,), arg11, tl.int32)
    v62 = v41 * v61
    v63 = tl.full((512,), arg9, tl.int32)
    v64 = v62 - v63
    v65 = v49 * v46
    v66 = v65 * v53
    v67 = v66 * v51
    v68 = v67 + v54
    v69 = v68 * v43
    v70 = v69 + v44
    v71 = v70 * v40
    v72 = v71
    v73 = v41
    v74 = v73 + v72
    v75 = arg20 + v74
    v76 = v65 + v50
    v77 = tl.full((512,), arg4, tl.int32)
    v78 = v76 * v77
    v79 = tl.full((512,), arg5, tl.int32)
    v80 = v78 * v79
    v81 = v80
    v82 = tl.full((512,), arg17, tl.int32)
    v83 = v49 * v82
    v84 = v83 + v56
    v85 = tl.full((512,), v7, tl.int32)
    v86 = v84 * v85
    v87 = v86 * v51
    v88 = v87 * v53
    v89 = v88 * v43
    v90 = v89 * v40
    v91 = v90
    v92 = v84 * v51
    v93 = v92 * v53
    v94 = v93 * v43
    v95 = v94 * v40
    v96 = v95
    v98 = v75
    for v97 in range(v3, v14, v2):
        v99 = v97
        v100 = v99 * arg7
        v101 = v99 * arg12
        v102 = tl.full((512,), v101, tl.int32)
        v103 = v60 + v102
        v104 = v103.to(tl.float32)
        v106 = v98
        for v105 in range(v3, v18, v2):
            v107 = v105
            v108 = v100 + v107
            v109 = v108 * v7
            v110 = v109 * arg18
            v111 = tl.full((512,), v110, tl.int32)
            v112 = v111 + v44
            v113 = v112 * v40
            v114 = v113 + v41
            v115 = v109 + v6
            v116 = v115 * arg18
            v117 = tl.full((512,), v116, tl.int32)
            v118 = v117 + v44
            v119 = v118 * v40
            v120 = v119 + v41
            v121 = v108 * arg18
            v122 = tl.full((512,), v121, tl.int32)
            v123 = v122 + v44
            v124 = v123 * v40
            v125 = v124 + v41
            v126 = v114
            v127 = v126 + v91
            v128 = arg2 + v127
            v129 = tl.load(v128, mask=v34)
            v130 = v120
            v131 = v130 + v91
            v132 = arg2 + v131
            v133 = tl.load(v132, mask=v34)
            v134 = v125
            v135 = v134 + v96
            v136 = arg3 + v135
            v137 = tl.load(v136, mask=v34)
            v138 = v104 + v129
            v139 = v107 * arg13
            v140 = tl.full((512,), v139, tl.int32)
            v141 = v64 + v140
            v142 = v141.to(tl.float32)
            v143 = v142 + v133
            v144 = tl.full((512,), v4, tl.float32)
            v145 = v138 > v144
            v146 = v143 > v144
            v147 = tl.full((512,), v19, tl.float32)
            v148 = v138 < v147
            v149 = tl.full((512,), v20, tl.float32)
            v150 = v143 < v149
            v151 = v148 & v150
            v152 = v146 & v151
            v153 = v145 & v152
            v154 = v34 & v153
            v155 = tl.floor(v138)
            v156 = v155.to(tl.int32)
            v157 = v156 * v79
            v158 = v157
            v159 = tl.floor(v143)
            v160 = v159.to(tl.int32)
            v161 = v160
            v162 = tl.full((512,), v6, tl.int32)
            v163 = v156 + v162
            v164 = v163 * v79
            v165 = v164
            v166 = v160 + v162
            v167 = v156.to(tl.float32)
            v168 = v138 - v167
            v169 = v160.to(tl.float32)
            v170 = v143 - v169
            v171 = tl.full((512,), v10, tl.float32)
            v172 = v171 - v168
            v173 = v171 - v170
            v174 = tl.full((512,), v9, tl.int32)
            v175 = v156 >= v174
            v176 = v160 >= v174
            v177 = v175 & v176
            v178 = v154 & v177
            v179 = v158 + v161
            v180 = v179 + v81
            v181 = arg1 + v180
            v182 = tl.load(v181, mask=v178)
            v183 = tl.full((512,), v5, tl.float32)
            v184 = tl.where(v177, v182, v183)
            v185 = tl.full((512,), v23, tl.int32)
            v186 = v166 <= v185
            v187 = v175 & v186
            v188 = v154 & v187
            v189 = tl.full((512,), v2, tl.int32)
            v190 = v179 + v189
            v191 = v190 + v81
            v192 = arg1 + v191
            v193 = tl.load(v192, mask=v188)
            v194 = tl.where(v187, v193, v183)
            v195 = tl.full((512,), v24, tl.int32)
            v196 = v163 <= v195
            v197 = v196 & v176
            v198 = v154 & v197
            v199 = v165 + v161
            v200 = v199 + v81
            v201 = arg1 + v200
            v202 = tl.load(v201, mask=v198)
            v203 = tl.where(v197, v202, v183)
            v204 = v196 & v186
            v205 = v154 & v204
            v206 = v199 + v189
            v207 = v206 + v81
            v208 = arg1 + v207
            v209 = tl.load(v208, mask=v205)
            v210 = tl.where(v204, v209, v183)
            v211 = v172 * v173
            v212 = v172 * v170
            v213 = v168 * v173
            v214 = v168 * v170
            v215 = v211 * v184
            v216 = v212 * v194
            v217 = v215 + v216
            v218 = v213 * v203
            v219 = v217 + v218
            v220 = v214 * v210
            v221 = v219 + v220
            v222 = tl.where(v153, v221, v183)
            v223 = v222 * v137
            v224 = v106 + v3
            tl.store(v224, v223, mask=v34)
            v225 = v106 + v22
            v226 = tl.where(v34, v225, v106)
            v106 = v226
        v227 = tl.where(v34, v106, v98)
        v98 = v227

def launch_hecbench_master_deformable_im2col_f32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15, arg16, arg17, arg18, arg19, arg20):
    v0 = 0
    v1 = 1
    v2 = 511
    v3 = 512
    v4 = arg0 + v2
    v5 = v4 // v3
    v6 = int(v5)
    grid = (v6,)
    launch_hecbench_master_deformable_im2col_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15, arg16, arg17, arg18, arg19, arg20, BLOCK=128)

