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
    restore_value=["arg1"],
)
@triton.jit
def launch_hecbench_master_convolution1d_conv1d_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = -1
    v1 = 1024
    v2 = 0.0
    v3 = 2
    v4 = tl.program_id(0)
    v5 = v4
    v6 = arg3
    v7 = arg4 // v3
    v8 = v7
    v9 = arg4
    v10 = tl.arange(0, 1024)
    v11 = tl.full((1024,), v2, tl.float32)
    v13 = v11
    for v12 in range(0, v9):
        v14 = v5 * v1
        v15 = tl.full((1024,), v14, tl.int32)
        v16 = v10 + v15
        v17 = tl.full((1024,), v12, tl.int32)
        v18 = v16 + v17
        v19 = tl.full((1024,), v8, tl.int32)
        v20 = v19 <= v18
        v21 = v6 + v8
        v22 = tl.full((1024,), v21, tl.int32)
        v23 = v18 < v22
        v24 = v20 & v23
        v25 = v8 * v0
        v26 = tl.full((1024,), v25, tl.int32)
        v27 = v10 + v26
        v28 = v27 + v15
        v29 = v28 + v17
        v30 = arg0 + v29
        v31 = tl.load(v30, mask=v24)
        v32 = arg2 + v12
        v33 = v32 + tl.full((1024,), 0, tl.int32)
        v36 = tl.max(v24.to(tl.int32), axis=0)
        v37 = v36 != 0
        v35 = tl.load(v32, mask=v37, other=0)
        v38 = tl.full((1024,), v35, tl.float32)
        v34 = tl.where(v24, v38, tl.full((1024,), 0, tl.float32))
        v39 = v31 * v34
        v40 = tl.where(v24, v39, v11)
        v41 = v13 + v40
        v13 = v41
    v42 = v5 * v1
    v43 = tl.full((1024,), v42, tl.int32)
    v44 = v10 + v43
    v45 = arg1 + v44
    tl.store(v45, v13)

def launch_hecbench_master_convolution1d_conv1d_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 1024
    v1 = arg3 // v0
    v2 = int(v1)
    grid = (v2,)
    launch_hecbench_master_convolution1d_conv1d_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

