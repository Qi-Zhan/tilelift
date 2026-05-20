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
    restore_value=["arg2"],
)
@triton.jit
def launch_hecbench_master_relu_vmaxs4_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 24
    v2 = 16
    v3 = 8
    v4 = 0
    v5 = -256
    v6 = 128
    v7 = 255
    v8 = tl.program_id(0)
    v9 = v8
    v10 = arg0
    v11 = tl.arange(0, 256)
    v12 = v9 * v0
    v13 = tl.full((256,), v12, tl.int32)
    v14 = v11 + v13
    v15 = tl.full((256,), v10, tl.int32)
    v16 = v14 < v15
    v17 = arg1 + v14
    v18 = tl.load(v17, mask=v16)
    v19 = tl.full((256,), v7, tl.int32)
    v20 = v18 & v19
    v21 = tl.full((256,), v6, tl.int32)
    v22 = v20 >= v21
    v23 = tl.full((256,), v5, tl.int32)
    v24 = v20 + v23
    v25 = tl.where(v22, v24, v20)
    v26 = tl.full((256,), v4, tl.int32)
    v27 = v25 > v26
    v28 = tl.where(v27, v25, v26)
    v29 = v28 & v19
    v30 = tl.full((256,), v3, tl.int32)
    v31 = v18 >> v30
    v32 = v31 & v19
    v33 = v32 >= v21
    v34 = v32 + v23
    v35 = tl.where(v33, v34, v32)
    v36 = v35 > v26
    v37 = tl.where(v36, v35, v26)
    v38 = v37 & v19
    v39 = v38 << v30
    v40 = v29 | v39
    v41 = tl.full((256,), v2, tl.int32)
    v42 = v18 >> v41
    v43 = v42 & v19
    v44 = v43 >= v21
    v45 = v43 + v23
    v46 = tl.where(v44, v45, v43)
    v47 = v46 > v26
    v48 = tl.where(v47, v46, v26)
    v49 = v48 & v19
    v50 = v49 << v41
    v51 = v40 | v50
    v52 = tl.full((256,), v1, tl.int32)
    v53 = v18 >> v52
    v54 = v53 & v19
    v55 = v54 >= v21
    v56 = v54 + v23
    v57 = tl.where(v55, v56, v54)
    v58 = v57 > v26
    v59 = tl.where(v58, v57, v26)
    v60 = v59 & v19
    v61 = v60 << v52
    v62 = v51 | v61
    v63 = arg2 + v14
    tl.store(v63, v62, mask=v16)

def launch_hecbench_master_relu_vmaxs4(arg0, arg1, arg2):
    v0 = 256
    v1 = 255
    v2 = arg0 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_relu_vmaxs4_kernel[grid](arg0, arg1, arg2, BLOCK=128)

