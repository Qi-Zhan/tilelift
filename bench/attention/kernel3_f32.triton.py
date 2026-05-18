import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_attention_kernel3_f32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0.0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg4
    v5 = arg3
    v6 = tl.arange(0, 256)
    v7 = tl.full((256,), v4, tl.int32)
    v8 = tl.full((256,), v3, tl.int32)
    mask0 = -v6 - v8 * 256 + v7 - 1 >= 0
    v9 = tl.full((256,), v1, tl.float32)
    v11 = v9
    for v10 in range(0, v5):
        v12 = arg0 + v10
        v13 = v12 + tl.full((256,), 0, tl.int32)
        v16 = tl.max(mask0.to(tl.int32), axis=0)
        v17 = v16 != 0
        v15 = tl.load(v12, mask=v17, other=0)
        v18 = tl.full((256,), v15, tl.float32)
        v14 = tl.where(mask0, v18, tl.full((256,), 0, tl.float32))
        v19 = v10 * v4
        v20 = tl.full((256,), v19, tl.int32)
        v21 = v20 + v6
        v22 = v3 * v0
        v23 = tl.full((256,), v22, tl.int32)
        v24 = v21 + v23
        v25 = arg1 + v24
        v26 = tl.load(v25, mask=mask0)
        v27 = v14 * v26
        v28 = v11 + v27
        v11 = v28
    v29 = v3 * v0
    v30 = tl.full((256,), v29, tl.int32)
    v31 = v6 + v30
    v32 = arg2 + v31
    tl.store(v32, v11, mask=mask0)

def launch_hecbench_master_attention_kernel3_f32(arg0, arg1, arg2, arg3, arg4):
    v0 = 255
    v1 = 256
    v2 = arg4 + v0
    v3 = v2 // v1
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_attention_kernel3_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

