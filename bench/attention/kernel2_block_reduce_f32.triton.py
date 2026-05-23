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
def launch_hecbench_master_attention_kernel2_block_reduce_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 0
    v1 = 256
    v2 = 255
    v3 = -1
    v4 = 0.0
    v5 = tl.program_id(0)
    v6 = v5
    v7 = arg5
    v8 = arg4
    v9 = tl.arange(0, 256)
    v10 = tl.full((256,), v4, tl.float32)
    v11 = arg0 + v0
    v12 = tl.load(v11)
    v14 = v10
    for v13 in range(0, ((v8 + 255) // 256)):
        v15 = tl.full((256,), v3, tl.int32)
        v16 = v9 * v15
        v17 = tl.full((256,), v8, tl.int32)
        v18 = v16 + v17
        v19 = tl.full((256,), v2, tl.int32)
        v20 = v18 + v19
        v21 = tl.full((256,), v1, tl.int32)
        v22 = v20 // v21
        v23 = tl.full((256,), v13, tl.int32)
        v24 = v23 < v22
        v25 = v13 * v1
        v26 = tl.full((256,), v25, tl.int32)
        v27 = v9 + v26
        v28 = arg1 + v27
        v29 = tl.load(v28, mask=v24)
        v30 = libdevice.fast_expf(v29)
        v31 = tl.full((256,), v12, tl.float32)
        v32 = libdevice.fast_dividef(v30, v31)
        v33 = tl.full((256,), v7, tl.int32)
        v34 = v27 * v33
        v35 = tl.full((256,), v6, tl.int32)
        v36 = v34 + v35
        v37 = arg2 + v36
        v38 = tl.load(v37, mask=v24)
        v39 = v32 * v38
        v40 = v14 + v39
        v41 = tl.where(v24, v40, v14)
        v14 = v41
    v42 = tl.sum(v14, axis=0)
    v43 = tl.full((256,), v42, tl.float32)
    v44 = tl.full((256,), v0, tl.int32)
    v45 = v44 == v9
    v46 = arg3 + v6
    v47 = v46 + tl.full((256,), 0, tl.int32)
    tl.store(v47, v43, mask=v45)

def launch_hecbench_master_attention_kernel2_block_reduce_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = int(arg5)
    grid = (v0,)
    launch_hecbench_master_attention_kernel2_block_reduce_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

