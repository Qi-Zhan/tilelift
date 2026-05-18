import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_convolution1d_conv1d_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 1024
    v1 = -1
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
        v14 = tl.full((1024,), v12, tl.int32)
        v15 = tl.full((1024,), v8, tl.int32)
        v16 = tl.full((1024,), v6, tl.int32)
        v17 = tl.full((1024,), v5, tl.int32)
        mask0 = (v14 + v10 + v17 * 1024 - v15 >= 0) & ( -v14 - v10 - v17 * 1024 + v15 + v16 - 1 >= 0)
        v18 = v14 + v10
        v19 = v8 * v1
        v20 = tl.full((1024,), v19, tl.int32)
        v21 = v18 + v20
        v22 = v5 * v0
        v23 = tl.full((1024,), v22, tl.int32)
        v24 = v21 + v23
        v25 = arg0 + v24
        v26 = tl.load(v25, mask=mask0)
        v27 = arg2 + v12
        v28 = v27 + tl.full((1024,), 0, tl.int32)
        v31 = tl.max(mask0.to(tl.int32), axis=0)
        v32 = v31 != 0
        v30 = tl.load(v27, mask=v32, other=0)
        v33 = tl.full((1024,), v30, tl.float32)
        v29 = tl.where(mask0, v33, tl.full((1024,), 0, tl.float32))
        v34 = v26 * v29
        v35 = tl.where(mask0, v34, v11)
        v36 = v13 + v35
        v13 = v36
    v37 = v5 * v0
    v38 = tl.full((1024,), v37, tl.int32)
    v39 = v10 + v38
    v40 = arg1 + v39
    tl.store(v40, v13)

def launch_hecbench_master_convolution1d_conv1d_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 1024
    v1 = arg3 // v0
    v2 = int(v1)
    grid = (v2,)
    launch_hecbench_master_convolution1d_conv1d_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

