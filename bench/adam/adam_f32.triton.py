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
    restore_value=["arg0", "arg1", "arg2"],
)
@triton.jit
def launch_hecbench_master_adam_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0.100000024
    v2 = 9.99987125E-4
    v3 = 1.0
    v4 = 0.5
    v5 = 0.00100000005
    v6 = 256.0
    v7 = 9.99999993E-9
    v8 = 0.999000012
    v9 = 0.899999976
    v10 = tl.program_id(0)
    v11 = v10
    v12 = arg4
    v13 = arg5
    v14 = tl.arange(0, 256)
    v15 = v11 * v0
    v16 = tl.full((256,), v15, tl.int32)
    v17 = v14 + v16
    v18 = tl.full((256,), v12, tl.int32)
    v19 = v17 < v18
    v20 = arg3 + v17
    v21 = tl.load(v20, mask=v19)
    v22 = arg1 + v17
    v23 = tl.load(v22, mask=v19)
    v24 = arg2 + v17
    v25 = tl.load(v24, mask=v19)
    v26 = arg0 + v17
    v27 = tl.load(v26, mask=v19)
    v29 = v23
    v30 = v25
    v31 = v27
    for v28 in range(1, (v13 + 1)):
        v32 = v28
        v33 = tl.full((256,), v6, tl.float32)
        v34 = libdevice.fast_dividef(v21, v33)
        v35 = tl.full((256,), v9, tl.float32)
        v36 = v29 * v35
        v37 = tl.full((256,), v1, tl.float32)
        v38 = v34 * v37
        v39 = v36 + v38
        v40 = tl.where(v19, v39, v29)
        v41 = tl.full((256,), v8, tl.float32)
        v42 = v30 * v41
        v43 = tl.full((256,), v2, tl.float32)
        v44 = v34 * v43
        v45 = v44 * v34
        v46 = v42 + v45
        v47 = tl.where(v19, v46, v30)
        v48 = v32.to(tl.float32)
        v49 = tl.exp(v48 * tl.log(v9))
        v50 = v3 - v49
        v51 = tl.full((256,), v50, tl.float32)
        v52 = libdevice.fast_dividef(v40, v51)
        v53 = tl.exp(v48 * tl.log(v8))
        v54 = v3 - v53
        v55 = tl.full((256,), v54, tl.float32)
        v56 = libdevice.fast_dividef(v46, v55)
        v57 = tl.full((256,), v7, tl.float32)
        v58 = v56 + v57
        v59 = tl.sqrt(v58)
        v60 = libdevice.fast_dividef(v52, v59)
        v61 = tl.full((256,), v4, tl.float32)
        v62 = v31 * v61
        v63 = v60 + v62
        v64 = tl.full((256,), v5, tl.float32)
        v65 = v63 * v64
        v66 = v31 - v65
        v67 = tl.where(v19, v66, v31)
        v29 = v40
        v30 = v47
        v31 = v67
    tl.store(v22, v29, mask=v19)
    tl.store(v24, v30, mask=v19)
    tl.store(v26, v31, mask=v19)

def launch_hecbench_master_adam_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 256
    v1 = 255
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_adam_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

