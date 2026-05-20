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
def launch_hecbench_master_upsample_backward2_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 15
    v1 = 1
    v2 = 64
    v3 = 4
    v4 = 32
    v5 = 2
    v6 = 16
    v7 = tl.program_id(0)
    v8 = tl.program_id(1)
    v9 = tl.program_id(2)
    v10 = tl.arange(0, 256)
    v11 = tl.full((256,), v0, tl.int32)
    v12 = v10 & v11
    v13 = v7
    v14 = v13 * v6
    v15 = tl.full((256,), v14, tl.int32)
    v16 = v12 + v15
    v17 = tl.full((256,), v3, tl.int32)
    v18 = v10 >> v17
    v19 = v8
    v20 = v19 * v6
    v21 = tl.full((256,), v20, tl.int32)
    v22 = v18 + v21
    v23 = arg5
    v24 = tl.full((256,), v23, tl.int32)
    v25 = v22 * v24
    v26 = v16 + v25
    v27 = v9
    v28 = arg4
    v29 = v27 * v28
    v30 = v29 * v23
    v31 = tl.full((256,), v30, tl.int32)
    v32 = v26 + v31
    v33 = arg0 + v32
    v34 = tl.full((256,), v5, tl.int32)
    v35 = v12 * v34
    v36 = v13 * v4
    v37 = tl.full((256,), v36, tl.int32)
    v38 = v35 + v37
    v39 = v18 * v17
    v40 = v19 * v2
    v41 = tl.full((256,), v40, tl.int32)
    v42 = v39 + v41
    v43 = v42 * v24
    v44 = v38 + v43
    v45 = v30 * v3
    v46 = tl.full((256,), v45, tl.int32)
    v47 = v44 + v46
    v48 = arg1 + v47
    v49 = v16 < v24
    v50 = tl.full((256,), v28, tl.int32)
    v51 = v22 < v50
    v52 = v49 & v51
    v53 = tl.load(v48, mask=v52)
    v54 = tl.full((256,), v1, tl.int32)
    v55 = v47 + v54
    v56 = arg1 + v55
    v57 = tl.load(v56, mask=v52)
    v58 = v53 + v57
    v59 = v23 * v5
    v60 = tl.full((256,), v59, tl.int32)
    v61 = v35 + v60
    v62 = v61 + v37
    v63 = v62 + v43
    v64 = v63 + v46
    v65 = arg1 + v64
    v66 = tl.load(v65, mask=v52)
    v67 = v58 + v66
    v68 = v64 + v54
    v69 = arg1 + v68
    v70 = tl.load(v69, mask=v52)
    v71 = v67 + v70
    tl.store(v33, v71, mask=v52)

def launch_hecbench_master_upsample_backward2(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 15
    v1 = 16
    v2 = arg5 + v0
    v3 = v2 // v1
    v4 = arg4 + v0
    v5 = v4 // v1
    v6 = arg2 * arg3
    v7 = int(v3)
    v8 = int(v5)
    v9 = int(v6)
    grid = (v7, v8, v9)
    launch_hecbench_master_upsample_backward2_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

