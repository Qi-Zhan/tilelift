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
    restore_value=["arg2", "arg3"],
)
@triton.jit
def launch_hecbench_master_reshape_kv_cache_f32_fp8_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, BLOCK: tl.constexpr):
    v0 = 16384.0
    v1 = 4096
    v2 = 8
    v3 = 0
    v4 = 1139802112
    v5 = -2147483648
    v6 = 127
    v7 = 1015021568
    v8 = 20
    v9 = 1
    v10 = 24
    v11 = -1006108673
    v12 = -1182793728
    v13 = 16
    v14 = 512
    v15 = 32
    v16 = 8
    v17 = 32
    v18 = 256
    v19 = 4096
    v20 = 131072
    v21 = tl.program_id(0)
    v22 = v21
    v23 = arg4 + v22
    v24 = tl.load(v23)
    v25 = v24 >= v3
    v26 = v24 // v15
    v27 = v24 % v15
    v28 = v27 * v16
    v29 = v28
    v30 = v27
    v31 = v26 * v20
    v32 = v31
    v33 = tl.arange(0, 512)
    v34 = v33
    v35 = tl.full((512,), v13, tl.int32)
    v36 = v34 // v35
    v37 = tl.full((512,), v19, tl.int32)
    v38 = v36 * v37
    v39 = v38
    v40 = v34 % v35
    v41 = tl.full((512,), v18, tl.int32)
    v42 = v40 * v41
    v43 = v42
    v44 = tl.full((512,), v14, tl.int32)
    v45 = v34 < v44
    v46 = tl.full((512,), v25, tl.int1)
    v47 = v46 & v45
    v48 = tl.arange(0, 8)
    v49 = tl.expand_dims(v48, 0)
    v50 = tl.broadcast_to(v49, (512, 8))
    v51 = tl.full((512, 8), v29, tl.int32)
    v52 = v50 + v51
    v53 = tl.expand_dims(v43, 1)
    v54 = tl.broadcast_to(v53, (512, 8))
    v55 = v52 + v54
    v56 = tl.expand_dims(v39, 1)
    v57 = tl.broadcast_to(v56, (512, 8))
    v58 = v55 + v57
    v59 = tl.full((512, 8), v32, tl.int32)
    v60 = v58 + v59
    v61 = arg2 + v60
    v62 = tl.expand_dims(v33, 1)
    v63 = tl.broadcast_to(v62, (512, 8))
    v64 = tl.full((512, 8), v2, tl.int32)
    v65 = v63 * v64
    v66 = tl.full((512, 8), v22, tl.int32)
    v67 = tl.full((512, 8), v1, tl.int32)
    v68 = v66 * v67
    v69 = v65 + v68
    v70 = v69 + v50
    v71 = arg0 + v70
    v72 = tl.expand_dims(v47, 1)
    v73 = tl.broadcast_to(v72, (512, 8))
    v74 = tl.load(v71, mask=v73)
    v75 = tl.full((512, 8), arg10, tl.float32)
    v76 = libdevice.fast_dividef(v74, v75)
    v77 = v76.to(tl.int32, bitcast=True)
    v78 = tl.full((512, 8), v5, tl.int32)
    v79 = v77 & v78
    v80 = v77 ^ v79
    v81 = tl.full((512, 8), v4, tl.int32)
    v82 = v80 >= v81
    v83 = tl.full((512, 8), v6, tl.int8)
    v84 = tl.full((512, 8), v7, tl.int32)
    v85 = v80 < v84
    v86 = v80.to(tl.float32, bitcast=True)
    v87 = tl.full((512, 8), v0, tl.float32)
    v88 = v86 + v87
    v89 = v88.to(tl.int32, bitcast=True)
    v90 = tl.full((512, 8), v12, tl.int32)
    v91 = v89 + v90
    v92 = v91.to(tl.int8)
    v93 = tl.full((512, 8), v11, tl.int32)
    v94 = v80 + v93
    v95 = tl.full((512, 8), v8, tl.int32)
    v96 = v80 >> v95
    v97 = tl.full((512, 8), v9, tl.int32)
    v98 = v96 & v97
    v99 = v98.to(tl.int8)
    v100 = v99.to(tl.int32)
    v101 = v94 + v100
    v102 = v101 >> v95
    v103 = v102.to(tl.int8)
    v104 = tl.where(v85, v92, v103)
    v105 = tl.where(v82, v83, v104)
    v106 = tl.full((512, 8), v10, tl.int32)
    v107 = v79 >> v106
    v108 = v107.to(tl.int8)
    v109 = v105 | v108
    tl.store(v61, v109, mask=v73)
    v110 = tl.full((512,), v32, tl.int32)
    v111 = v110 + v39
    v112 = v111 + v43
    v113 = tl.full((512,), v30, tl.int32)
    v114 = v112 + v113
    v115 = tl.full((512, 8), v17, tl.int32)
    v116 = v50 * v115
    v117 = tl.expand_dims(v114, 1)
    v118 = tl.broadcast_to(v117, (512, 8))
    v119 = v116 + v118
    v120 = arg3 + v119
    v121 = v65 + v50
    v122 = v121 + v68
    v123 = arg1 + v122
    v124 = tl.load(v123, mask=v73)
    v125 = tl.full((512, 8), arg11, tl.float32)
    v126 = libdevice.fast_dividef(v124, v125)
    v127 = v126.to(tl.int32, bitcast=True)
    v128 = v127 & v78
    v129 = v127 ^ v128
    v130 = v129 >= v81
    v131 = v129 < v84
    v132 = v129.to(tl.float32, bitcast=True)
    v133 = v132 + v87
    v134 = v133.to(tl.int32, bitcast=True)
    v135 = v134 + v90
    v136 = v135.to(tl.int8)
    v137 = v129 + v93
    v138 = v129 >> v95
    v139 = v138 & v97
    v140 = v139.to(tl.int8)
    v141 = v140.to(tl.int32)
    v142 = v137 + v141
    v143 = v142 >> v95
    v144 = v143.to(tl.int8)
    v145 = tl.where(v131, v136, v144)
    v146 = tl.where(v130, v83, v145)
    v147 = v128 >> v106
    v148 = v147.to(tl.int8)
    v149 = v146 | v148
    tl.store(v120, v149, mask=v73)

def launch_hecbench_master_reshape_kv_cache_f32_fp8(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11):
    grid = (1024,)
    launch_hecbench_master_reshape_kv_cache_f32_fp8_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, BLOCK=128)

