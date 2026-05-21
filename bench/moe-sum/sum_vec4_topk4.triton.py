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
    restore_value=["arg0"],
)
@triton.jit
def launch_hecbench_master_moe_sum_vec4_topk4_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 3
    v1 = 2
    v2 = 1
    v3 = 4096
    v4 = 12288
    v5 = 4
    v6 = 12288
    v7 = 3072
    v8 = 1024
    v9 = 4
    v10 = 3
    v11 = 2
    v12 = 1
    v13 = 0.0
    v14 = tl.program_id(0)
    v15 = v14
    v16 = v14.to(tl.int64)
    v17 = v16 * v6
    v18 = tl.arange(0, 1024)
    for v19 in range(0, 3):
        v20 = v19 * v8
        v21 = tl.full((1024,), v20, tl.int32)
        v22 = v18 + v21
        v23 = v22
        v24 = v23.to(tl.int64)
        v25 = tl.full((1024,), v13, tl.float32)
        v27 = v25
        for v26 in range(0, 4):
            v28 = v26
            v29 = v28 * v7
            v30 = v29.to(tl.int64)
            v31 = v17 + v30
            v32 = tl.full((1024,), v31, tl.int64)
            v33 = v32 + v24
            v34 = tl.full((1024,), v9, tl.int64)
            v35 = v33 * v34
            v36 = v35
            v37 = arg1 + v36
            v38 = tl.load(v37)
            v39 = v27 + v38
            v27 = v39
        v41 = v25
        for v40 in range(0, 4):
            v42 = v40
            v43 = v42 * v7
            v44 = v43.to(tl.int64)
            v45 = v17 + v44
            v46 = tl.full((1024,), v45, tl.int64)
            v47 = v46 + v24
            v48 = tl.full((1024,), v9, tl.int64)
            v49 = v47 * v48
            v50 = tl.full((1024,), v12, tl.int64)
            v51 = v49 + v50
            v52 = v51
            v53 = arg1 + v52
            v54 = tl.load(v53)
            v55 = v41 + v54
            v41 = v55
        v57 = v25
        for v56 in range(0, 4):
            v58 = v56
            v59 = v58 * v7
            v60 = v59.to(tl.int64)
            v61 = v17 + v60
            v62 = tl.full((1024,), v61, tl.int64)
            v63 = v62 + v24
            v64 = tl.full((1024,), v9, tl.int64)
            v65 = v63 * v64
            v66 = tl.full((1024,), v11, tl.int64)
            v67 = v65 + v66
            v68 = v67
            v69 = arg1 + v68
            v70 = tl.load(v69)
            v71 = v57 + v70
            v57 = v71
        v73 = v25
        for v72 in range(0, 4):
            v74 = v72
            v75 = v74 * v7
            v76 = v75.to(tl.int64)
            v77 = v17 + v76
            v78 = tl.full((1024,), v77, tl.int64)
            v79 = v78 + v24
            v80 = tl.full((1024,), v9, tl.int64)
            v81 = v79 * v80
            v82 = tl.full((1024,), v10, tl.int64)
            v83 = v81 + v82
            v84 = v83
            v85 = arg1 + v84
            v86 = tl.load(v85)
            v87 = v73 + v86
            v73 = v87
        v88 = tl.full((1024,), v5, tl.int32)
        v89 = v18 * v88
        v90 = v15 * v4
        v91 = tl.full((1024,), v90, tl.int32)
        v92 = v89 + v91
        v93 = v19 * v3
        v94 = tl.full((1024,), v93, tl.int32)
        v95 = v92 + v94
        v96 = arg0 + v95
        tl.store(v96, v27)
        v97 = tl.full((1024,), v2, tl.int32)
        v98 = v95 + v97
        v99 = arg0 + v98
        tl.store(v99, v41)
        v100 = tl.full((1024,), v1, tl.int32)
        v101 = v95 + v100
        v102 = arg0 + v101
        tl.store(v102, v57)
        v103 = tl.full((1024,), v0, tl.int32)
        v104 = v95 + v103
        v105 = arg0 + v104
        tl.store(v105, v73)

def launch_hecbench_master_moe_sum_vec4_topk4_f32(arg0, arg1, arg2, arg3):
    v0 = int(arg3)
    grid = (v0,)
    launch_hecbench_master_moe_sum_vec4_topk4_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

