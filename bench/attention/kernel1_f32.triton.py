import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_attention_kernel1_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0.0
    v2 = 0
    v3 = tl.program_id(0)
    v4 = v3
    v5 = arg4
    v6 = arg5
    v7 = tl.arange(0, 256)
    v8 = tl.full((256,), v5, tl.int32)
    v9 = tl.full((256,), v4, tl.int32)
    mask0 = -v7 - v9 * 256 + v8 - 1 >= 0
    v10 = tl.full((256,), v1, tl.float32)
    v12 = v10
    for v11 in range(0, v6):
        v13 = v4 * v0
        v14 = tl.full((256,), v13, tl.int32)
        v15 = v7 + v14
        v16 = tl.full((256,), v6, tl.int32)
        v17 = v15 * v16
        v18 = tl.full((256,), v11, tl.int32)
        v19 = v18 + v17
        v20 = arg0 + v19
        v21 = tl.load(v20, mask=mask0)
        v22 = arg1 + v11
        v23 = v22 + tl.full((256,), 0, tl.int32)
        v26 = tl.max(mask0.to(tl.int32), axis=0)
        v27 = v26 != 0
        v25 = tl.load(v22, mask=v27, other=0)
        v28 = tl.full((256,), v25, tl.float32)
        v24 = tl.where(mask0, v28, tl.full((256,), 0, tl.float32))
        v29 = v21 * v24
        v30 = v12 + v29
        v12 = v30
    v31 = v4 * v0
    v32 = tl.full((256,), v31, tl.int32)
    v33 = v7 + v32
    v34 = arg2 + v33
    tl.store(v34, v12, mask=mask0)
    v35 = libdevice.fast_expf(v12)
    v36 = arg3 + v2
    v37 = v36 + tl.full((256,), 0, tl.int32)
    v38 = tl.atomic_add(v37, v35, sem="relaxed", mask=mask0)

def launch_hecbench_master_attention_kernel1_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 256
    v1 = 255
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_attention_kernel1_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

