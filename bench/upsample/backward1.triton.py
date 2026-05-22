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
def launch_hecbench_master_upsample_backward1_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 256
    v2 = 0
    v3 = 2
    v4 = 2
    v5 = 0.0
    v6 = tl.program_id(0)
    v7 = v6
    v8 = arg2
    v9 = arg3
    v10 = v8 * v9
    v11 = arg4
    v12 = arg5
    v13 = arg5
    v14 = v11 * v4
    v15 = v12 * v4
    v16 = v14 * v15
    v17 = v11 * v12
    v18 = v9 * v17
    v19 = v10 * v17
    v20 = v19
    v21 = v13 * v3
    v22 = v6.to(tl.int64)
    v23 = v22 * v1
    v24 = tl.arange(0, 256)
    v25 = v24
    v26 = v25.to(tl.int64)
    v27 = tl.full((256,), v23, tl.int64)
    v28 = v27 + v26
    v29 = tl.full((256,), v12, tl.int64)
    v30 = v28 % v29
    v31 = v30
    v32 = v28
    v33 = tl.full((256,), v13, tl.int32)
    v34 = v32 % v33
    v35 = v34 + v33
    v36 = tl.full((256,), v2, tl.int32)
    v37 = v34 < v36
    v38 = tl.where(v37, v35, v34)
    v39 = v28 // v29
    v40 = tl.full((256,), v11, tl.int64)
    v41 = v39 % v40
    v42 = tl.full((256,), v4, tl.int64)
    v43 = v41 * v42
    v44 = tl.full((256,), v15, tl.int64)
    v45 = v43 * v44
    v46 = v45
    v47 = v41 * v29
    v48 = v47
    v49 = tl.full((256,), v17, tl.int64)
    v50 = v28 // v49
    v51 = tl.full((256,), v9, tl.int64)
    v52 = v50 % v51
    v53 = tl.full((256,), v16, tl.int64)
    v54 = v52 * v53
    v55 = v54
    v56 = v52 * v49
    v57 = v56
    v58 = tl.full((256,), v18, tl.int64)
    v59 = v28 // v58
    v60 = v59 * v51
    v61 = v60 * v53
    v62 = v61
    v63 = v60 * v49
    v64 = v63
    v65 = v7 * v0
    v66 = tl.full((256,), v65, tl.int32)
    v67 = v24 + v66
    v68 = tl.full((256,), v20, tl.int32)
    v69 = v67 < v68
    v70 = tl.full((256,), v3, tl.int32)
    v71 = v31 * v70
    v72 = tl.full((256,), v5, tl.float32)
    v74 = v72
    for v73 in range(0, 2):
        v75 = v73 * v21
        v77 = v74
        for v76 in range(0, 2):
            v78 = tl.full((256,), v76, tl.int32)
            v79 = v78 + v62
            v80 = v79 + v55
            v81 = v80 + v46
            v82 = v81 + v71
            v83 = tl.full((256,), v75, tl.int32)
            v84 = v82 + v83
            v85 = arg1 + v84
            v86 = tl.load(v85, mask=v69)
            v87 = v77 + v86
            v88 = tl.where(v69, v87, v77)
            v77 = v88
        v89 = tl.where(v69, v77, v74)
        v74 = v89
    v90 = v64 + v57
    v91 = v90 + v48
    v92 = v91 + v38
    v93 = arg0 + v92
    tl.store(v93, v74, mask=v69)

def launch_hecbench_master_upsample_backward1(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 255
    v1 = 256
    v2 = int(arg2)
    v3 = int(arg3)
    v4 = v2 * v3
    v5 = int(arg4)
    v6 = v4 * v5
    v7 = int(arg5)
    v8 = v6 * v7
    v9 = v8 + v0
    v10 = v9 // v1
    v11 = int(v10)
    v12 = int(v11)
    grid = (v12,)
    launch_hecbench_master_upsample_backward1_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

