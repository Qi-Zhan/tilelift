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
    restore_value=["arg1"],
)
@triton.jit
def launch_hecbench_maxpool3d_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 6
    v1 = 3
    v2 = 7
    v3 = 4
    v4 = 16
    v5 = 2
    v6 = 8
    v7 = 0.0
    v8 = -1
    v9 = 4
    v10 = 8
    v11 = 2
    v12 = tl.program_id(0)
    v13 = tl.program_id(1)
    v14 = tl.program_id(2)
    v15 = tl.arange(0, 256)
    v16 = tl.full((256,), v2, tl.int32)
    v17 = v15 & v16
    v18 = v12
    v19 = v18 * v6
    v20 = tl.full((256,), v19, tl.int32)
    v21 = v17 + v20
    v22 = tl.full((256,), v1, tl.int32)
    v23 = v15 >> v22
    v24 = v23 & v16
    v25 = v13
    v26 = v25 * v6
    v27 = tl.full((256,), v26, tl.int32)
    v28 = v24 + v27
    v29 = tl.full((256,), v0, tl.int32)
    v30 = v15 >> v29
    v31 = v14
    v32 = v31 * v3
    v33 = tl.full((256,), v32, tl.int32)
    v34 = v30 + v33
    v35 = arg3 // v11
    v36 = v35
    v37 = tl.full((256,), v36, tl.int32)
    v38 = v34 * v37
    v39 = v28 + v38
    v40 = arg2 // v11
    v41 = v40
    v42 = tl.full((256,), v41, tl.int32)
    v43 = v39 * v42
    v44 = v21 + v43
    v45 = arg1 + v44
    v46 = tl.full((256,), v7, tl.float32)
    v48 = v46
    for v47 in range(0, 2):
        v49 = v42 <= v21
        v50 = tl.full((256,), v8, tl.int1)
        v51 = v13 * v10
        v52 = tl.full((256,), v51, tl.int32)
        v53 = v24
        v54 = v52 + v53
        v55 = tl.full((256,), v35, tl.int32)
        v56 = v54 >= v55
        v57 = tl.where(v49, v50, v56)
        v58 = v14 * v9
        v59 = tl.full((256,), v58, tl.int32)
        v60 = v30
        v61 = v59 + v60
        v62 = tl.full((256,), arg4, tl.int32)
        v63 = v61 >= v62
        v64 = tl.where(v57, v50, v63)
        v65 = v64 ^ v50
        v67 = v48
        for v66 in range(0, 2):
            v68 = tl.full((256,), v66, tl.int32)
            v69 = tl.full((256,), v5, tl.int32)
            v70 = v17 * v69
            v71 = v68 + v70
            v72 = v18 * v4
            v73 = tl.full((256,), v72, tl.int32)
            v74 = v71 + v73
            v75 = tl.full((256,), v47, tl.int32)
            v76 = v24 * v69
            v77 = v75 + v76
            v78 = v25 * v4
            v79 = tl.full((256,), v78, tl.int32)
            v80 = v77 + v79
            v81 = arg3
            v82 = tl.full((256,), v81, tl.int32)
            v83 = v34 * v82
            v84 = v80 + v83
            v85 = arg2
            v86 = tl.full((256,), v85, tl.int32)
            v87 = v84 * v86
            v88 = v74 + v87
            v89 = arg0 + v88
            v90 = tl.load(v89, mask=v65)
            v91 = tl.maximum(v67, v90)
            v92 = tl.where(v65, v91, v67)
            v67 = v92
        v93 = tl.where(v65, v67, v48)
        v48 = v93
    v94 = v42 <= v21
    v95 = tl.full((256,), v8, tl.int1)
    v96 = v13 * v10
    v97 = tl.full((256,), v96, tl.int32)
    v98 = v24
    v99 = v97 + v98
    v100 = tl.full((256,), v35, tl.int32)
    v101 = v99 >= v100
    v102 = tl.where(v94, v95, v101)
    v103 = v14 * v9
    v104 = tl.full((256,), v103, tl.int32)
    v105 = v30
    v106 = v104 + v105
    v107 = tl.full((256,), arg4, tl.int32)
    v108 = v106 >= v107
    v109 = tl.where(v102, v95, v108)
    v110 = v109 ^ v95
    tl.store(v45, v48, mask=v110)

def launch_hecbench_maxpool3d(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 2
    v1 = 8
    v2 = 4
    v3 = 7
    v4 = 3
    v5 = arg2 // v0
    v6 = arg3 // v0
    v7 = v5 + v3
    v8 = v7 // v1
    v9 = v6 + v3
    v10 = v9 // v1
    v11 = arg4 + v4
    v12 = v11 // v2
    v13 = int(v8)
    v14 = int(v10)
    v15 = int(v12)
    grid = (v13, v14, v15)
    launch_hecbench_maxpool3d_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

