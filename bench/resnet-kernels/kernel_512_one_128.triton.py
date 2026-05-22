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
    restore_value=["arg4"],
)
@triton.jit
def launch_hecbench_master_resnet_kernel_512_one_128_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 7
    v1 = 127
    v2 = 21
    v3 = 85
    v4 = -2048
    v5 = -512
    v6 = 4
    v7 = 10880
    v8 = 10752
    v9 = 2048
    v10 = 512
    v11 = 128
    v12 = 0.0
    v13 = tl.program_id(0)
    v14 = v13
    v15 = v14 * v10
    v16 = tl.arange(0, 512)
    v17 = tl.full((512,), v15, tl.int32)
    v18 = v16 + v17
    v19 = arg4 + v18
    v20 = tl.full((512,), v1, tl.int32)
    v21 = v16 & v20
    v22 = tl.full((512,), v14, tl.int32)
    v23 = tl.full((512,), v9, tl.int32)
    v24 = v22 * v23
    v25 = v21 + v24
    v26 = tl.full((512,), v11, tl.int32)
    v27 = v21 // v26
    v28 = tl.full((512,), v3, tl.int32)
    v29 = v27 + v28
    v30 = tl.full((512,), v6, tl.int32)
    v31 = v29 // v30
    v32 = tl.full((512,), v5, tl.int32)
    v33 = v31 * v32
    v34 = v25 + v33
    v35 = tl.full((512,), v7, tl.int32)
    v36 = v21 + v35
    v37 = tl.full((512,), v10, tl.int32)
    v38 = v36 // v37
    v39 = v38 * v37
    v40 = v34 + v39
    v41 = v38 // v30
    v42 = tl.full((512,), v4, tl.int32)
    v43 = v41 * v42
    v44 = v40 + v43
    v45 = v44 + v35
    v46 = arg0 + v45
    v47 = tl.load(v46)
    v48 = tl.full((512,), v0, tl.int32)
    v49 = v16 >> v48
    v50 = v49 * v26
    v51 = v21 + v50
    v52 = v51 + v24
    v53 = v49 + v27
    v54 = v53 // v30
    v55 = v54 * v32
    v56 = v52 + v55
    v57 = v51 // v37
    v58 = v57 * v37
    v59 = v56 + v58
    v60 = v57 // v30
    v61 = v60 * v42
    v62 = v59 + v61
    v63 = arg0 + v62
    v64 = tl.load(v63)
    v65 = v47 * v64
    v66 = v27 // v30
    v67 = v66 * v32
    v68 = v25 + v67
    v69 = v21 // v37
    v70 = v69 * v37
    v71 = v68 + v70
    v72 = tl.full((512,), v2, tl.int32)
    v73 = v69 + v72
    v74 = v73 // v30
    v75 = v74 * v42
    v76 = v71 + v75
    v77 = tl.full((512,), v8, tl.int32)
    v78 = v76 + v77
    v79 = arg0 + v78
    v80 = tl.load(v79)
    v81 = v65 + v80
    v82 = tl.full((512,), v12, tl.float32)
    v83 = v81 > v82
    v84 = tl.where(v83, v81, v82)
    tl.store(v19, v84)

def launch_hecbench_master_resnet_kernel_512_one_128(arg0, arg1, arg2, arg3, arg4):
    grid = (49,)
    launch_hecbench_master_resnet_kernel_512_one_128_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

