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
    restore_value=["arg3"],
)
@triton.jit
def launch_hecbench_master_softmax_naive_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0.0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg1
    v5 = arg0
    v6 = tl.arange(0, 256)
    v7 = v3 * v0
    v8 = tl.full((256,), v7, tl.int32)
    v9 = v6 + v8
    v10 = tl.full((256,), v5, tl.int32)
    v11 = v9 < v10
    v12 = tl.full((256,), v4, tl.int32)
    v13 = v9 * v12
    v14 = arg2 + v13
    v15 = tl.load(v14, mask=v11)
    v17 = v15
    for v16 in range(0, v4):
        v18 = tl.full((256,), v16, tl.int32)
        v19 = v18 + v13
        v20 = arg2 + v19
        v21 = tl.load(v20, mask=v11)
        v22 = tl.maximum(v17, v21)
        v17 = v22
    v23 = tl.full((256,), v1, tl.float32)
    v25 = v23
    for v24 in range(0, v4):
        v26 = tl.full((256,), v24, tl.int32)
        v27 = v26 + v13
        v28 = arg2 + v27
        v29 = tl.load(v28, mask=v11)
        v30 = v29 - v17
        v31 = tl.exp(v30)
        v32 = v25 + v31
        v25 = v32
    for v33 in range(0, v4):
        v34 = tl.full((256,), v33, tl.int32)
        v35 = v34 + v13
        v36 = arg2 + v35
        v37 = tl.load(v36, mask=v11)
        v38 = v37 - v17
        v39 = tl.exp(v38)
        v40 = libdevice.fast_dividef(v39, v25)
        v41 = arg3 + v35
        tl.store(v41, v40, mask=v11)

def launch_hecbench_master_softmax_naive_f32(arg0, arg1, arg2, arg3):
    v0 = 256
    v1 = 255
    v2 = arg0 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_softmax_naive_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

