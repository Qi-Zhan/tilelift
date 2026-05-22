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
        v23 = tl.where(v11, v22, v17)
        v17 = v23
    v24 = tl.full((256,), v1, tl.float32)
    v26 = v24
    for v25 in range(0, v4):
        v27 = tl.full((256,), v25, tl.int32)
        v28 = v27 + v13
        v29 = arg2 + v28
        v30 = tl.load(v29, mask=v11)
        v31 = v30 - v17
        v32 = tl.exp(v31)
        v33 = v26 + v32
        v34 = tl.where(v11, v33, v26)
        v26 = v34
    for v35 in range(0, v4):
        v36 = tl.full((256,), v35, tl.int32)
        v37 = v36 + v13
        v38 = arg2 + v37
        v39 = tl.load(v38, mask=v11)
        v40 = v39 - v17
        v41 = tl.exp(v40)
        v42 = libdevice.fast_dividef(v41, v26)
        v43 = arg3 + v37
        tl.store(v43, v42, mask=v11)

def launch_hecbench_master_softmax_naive_f32(arg0, arg1, arg2, arg3):
    v0 = 256
    v1 = 255
    v2 = arg0 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_softmax_naive_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

