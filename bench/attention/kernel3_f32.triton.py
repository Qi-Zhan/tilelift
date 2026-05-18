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
        v14 = tl.load(v13, mask=mask0)
        v15 = v10 * v4
        v16 = tl.full((256,), v15, tl.int32)
        v17 = v16 + v6
        v18 = v3 * v0
        v19 = tl.full((256,), v18, tl.int32)
        v20 = v17 + v19
        v21 = arg1 + v20
        v22 = tl.load(v21, mask=mask0)
        v23 = v14 * v22
        v24 = v11 + v23
        v11 = v24
    v25 = v3 * v0
    v26 = tl.full((256,), v25, tl.int32)
    v27 = v6 + v26
    v28 = arg2 + v27
    tl.store(v28, v11, mask=mask0)

def launch_hecbench_master_attention_kernel3_f32(arg0, arg1, arg2, arg3, arg4):
    v0 = 255
    v1 = 256
    v2 = arg4 + v0
    v3 = v2 // v1
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_attention_kernel3_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

