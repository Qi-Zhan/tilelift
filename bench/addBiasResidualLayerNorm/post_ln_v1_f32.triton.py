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
def launch_hecbench_master_add_bias_residual_layernorm_v1_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK: tl.constexpr):
    v0 = 1.0
    v1 = 256
    v2 = 9.99999997E-7
    v3 = 1
    v4 = 0
    v5 = 0.0
    v6 = tl.program_id(0)
    v7 = arg6 < v1
    v8 = tl.where(v7, arg6, v1)
    v9 = v8
    v10 = arg6.to(tl.float32)
    v11 = v6 * arg6
    v12 = tl.arange(0, 256)
    v13 = tl.full((256,), v9, tl.int32)
    v14 = v12 < v13
    v15 = v12
    v16 = tl.full((256,), v4, tl.int32)
    v17 = tl.full((256,), v5, tl.float32)
    v18 = tl.full((256,), arg6, tl.int32)
    v19 = v15 < v18
    v20 = tl.full((256,), v3, tl.int32)
    v21 = v16 < v20
    v22 = v19 & v21
    v23 = v14 & v22
    v24 = tl.full((256,), v11, tl.int32)
    v25 = v24 + v15
    v26 = v25
    v27 = arg0 + v26
    v28 = tl.load(v27, mask=v23)
    v29 = arg1 + v26
    v30 = tl.load(v29, mask=v23)
    v31 = arg2 + v12
    v32 = tl.load(v31, mask=v23)
    v33 = v28 + v30
    v34 = v33 + v32
    v35 = v17 + v34
    v36 = tl.where(v22, v35, v17)
    v37 = tl.sum(v36, axis=0)
    v38 = libdevice.fast_dividef(v37, v10)
    v39 = tl.full((256,), v38, tl.float32)
    v40 = v34 - v39
    v41 = v40 * v40
    v42 = v17 + v41
    v43 = tl.where(v22, v42, v17)
    v44 = tl.sum(v43, axis=0)
    v45 = libdevice.fast_dividef(v44, v10)
    v46 = v45 + v2
    v47 = tl.full((256,), v46, tl.float32)
    v48 = tl.sqrt(v47)
    v49 = tl.full((256,), v0, tl.float32)
    v50 = libdevice.fast_dividef(v49, v48)
    v51 = v40 * v50
    v52 = arg3 + v12
    v53 = tl.load(v52, mask=v23)
    v54 = v51 * v53
    v55 = arg4 + v12
    v56 = tl.load(v55, mask=v23)
    v57 = v54 + v56
    tl.store(v27, v57, mask=v23)

def launch_hecbench_master_add_bias_residual_layernorm_v1_f32(arg0, arg1, arg2, arg3, arg4, arg5, arg6):
    v0 = int(arg5)
    grid = (v0,)
    launch_hecbench_master_add_bias_residual_layernorm_v1_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK=128)

