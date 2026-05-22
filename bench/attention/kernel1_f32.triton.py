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
    restore_value=["arg2", "arg3"],
)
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
    v8 = v4 * v0
    v9 = tl.full((256,), v8, tl.int32)
    v10 = v7 + v9
    v11 = tl.full((256,), v5, tl.int32)
    v12 = v10 < v11
    v13 = tl.full((256,), v1, tl.float32)
    v15 = v13
    for v14 in range(0, v6):
        v16 = tl.full((256,), v6, tl.int32)
        v17 = v10 * v16
        v18 = tl.full((256,), v14, tl.int32)
        v19 = v18 + v17
        v20 = arg0 + v19
        v21 = tl.load(v20, mask=v12)
        v22 = arg1 + v14
        v23 = v22 + tl.full((256,), 0, tl.int32)
        v26 = tl.max(v12.to(tl.int32), axis=0)
        v27 = v26 != 0
        v25 = tl.load(v22, mask=v27, other=0)
        v28 = tl.full((256,), v25, tl.float32)
        v24 = tl.where(v12, v28, tl.full((256,), 0, tl.float32))
        v29 = v21 * v24
        v30 = v15 + v29
        v31 = tl.where(v12, v30, v15)
        v15 = v31
    v32 = arg2 + v10
    tl.store(v32, v15, mask=v12)
    v33 = libdevice.fast_expf(v15)
    v34 = arg3 + v2
    v35 = v34 + tl.full((256,), 0, tl.int32)
    v36 = tl.atomic_add(v35, v33, sem="relaxed", mask=v12)

def launch_hecbench_master_attention_kernel1_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 256
    v1 = 255
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_attention_kernel1_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

