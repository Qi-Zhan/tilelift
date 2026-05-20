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
def launch_hecbench_master_dense_embedding_esuhm3_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 1
    v1 = 0
    v2 = 256
    v3 = tl.program_id(0)
    v4 = v3
    v5 = arg3
    v6 = arg4 + v4
    v7 = tl.load(v6)
    v8 = v7
    v9 = v4 + v0
    v10 = arg4 + v9
    v11 = tl.load(v10)
    v12 = v11 - v7
    v13 = v12
    v14 = tl.arange(0, 256)
    for v15 in range(v1, v13, v2):
        v16 = tl.full((256,), v15, tl.int32)
        v17 = v16 + v14
        v18 = tl.full((256,), v13, tl.int32)
        v19 = v17 < v18
        v20 = tl.full((256,), v8, tl.int32)
        v21 = v20 + v17
        v22 = arg0 + v21
        v23 = tl.load(v22, mask=v19)
        v24 = tl.full((256,), v5, tl.int32)
        v25 = v17 % v24
        v26 = v4 * v5
        v27 = tl.full((256,), v26, tl.int32)
        v28 = v27 + v25
        v29 = arg1 + v28
        v30 = tl.load(v29, mask=v19)
        v31 = v23 + v30
        v32 = arg2 + v21
        tl.store(v32, v31, mask=v19)

def launch_hecbench_master_dense_embedding_esuhm3_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = int(arg5)
    grid = (v0,)
    launch_hecbench_master_dense_embedding_esuhm3_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

