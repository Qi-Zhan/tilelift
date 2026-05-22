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
def launch_hecbench_master_attention_kernel3_f32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0.0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg4
    v5 = arg3
    v6 = tl.arange(0, 256)
    v7 = v3 * v0
    v8 = tl.full((256,), v7, tl.int32)
    v9 = v6 + v8
    v10 = tl.full((256,), v4, tl.int32)
    v11 = v9 < v10
    v12 = tl.full((256,), v1, tl.float32)
    v14 = v12
    for v13 in range(0, v5):
        v15 = arg0 + v13
        v16 = v15 + tl.full((256,), 0, tl.int32)
        v19 = tl.max(v11.to(tl.int32), axis=0)
        v20 = v19 != 0
        v18 = tl.load(v15, mask=v20, other=0)
        v21 = tl.full((256,), v18, tl.float32)
        v17 = tl.where(v11, v21, tl.full((256,), 0, tl.float32))
        v22 = v13 * v4
        v23 = tl.full((256,), v22, tl.int32)
        v24 = v23 + v6
        v25 = v24 + v8
        v26 = arg1 + v25
        v27 = tl.load(v26, mask=v11)
        v28 = v17 * v27
        v29 = v14 + v28
        v30 = tl.where(v11, v29, v14)
        v14 = v30
    v31 = arg2 + v9
    tl.store(v31, v14, mask=v11)

def launch_hecbench_master_attention_kernel3_f32(arg0, arg1, arg2, arg3, arg4):
    v0 = 255
    v1 = 256
    v2 = arg4 + v0
    v3 = v2 // v1
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_attention_kernel3_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

