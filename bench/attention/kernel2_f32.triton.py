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
def launch_hecbench_master_attention_kernel2_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 0
    v1 = 256
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg3
    v5 = tl.arange(0, 256)
    v6 = v3 * v1
    v7 = tl.full((256,), v6, tl.int32)
    v8 = v5 + v7
    v9 = tl.full((256,), v4, tl.int32)
    v10 = v8 < v9
    v11 = arg1 + v8
    v12 = tl.load(v11, mask=v10)
    v13 = libdevice.fast_expf(v12)
    v14 = arg0 + v0
    v15 = tl.load(v14)
    v16 = tl.full((256,), v15, tl.float32)
    v17 = libdevice.fast_dividef(v13, v16)
    v18 = arg2 + v8
    tl.store(v18, v17, mask=v10)

def launch_hecbench_master_attention_kernel2_f32(arg0, arg1, arg2, arg3):
    v0 = 256
    v1 = 255
    v2 = arg3 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_attention_kernel2_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

