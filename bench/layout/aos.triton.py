import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_layout_aos_i32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 64
    v1 = 0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = v3 * v0
    v5 = tl.arange(0, 64)
    v6 = tl.full((64,), v4, tl.int32)
    v7 = v5 + v6
    v8 = tl.full((64,), v1, tl.int32)
    v10 = v8
    for v9 in range(0, 4096, 256):
        v11 = tl.arange(0, 256)
        v12 = tl.full((256,), v9, tl.int32)
        v13 = v11 + v12
        v14 = tl.expand_dims(v13, 1)
        v15 = tl.broadcast_to(v14, (256, 64))
        v16 = tl.expand_dims(v7, 0)
        v17 = tl.broadcast_to(v16, (256, 64))
        v18 = arg2
        v19 = tl.full((256, 64), v18, tl.int32)
        v20 = v15 * v19
        v21 = v20 + v17
        v22 = arg0 + v21
        v23 = tl.load(v22)
        v24 = tl.sum(v23, axis=0)
        v25 = v10 + v24
        v10 = v25
    v26 = arg1 + v7
    tl.store(v26, v10)

def launch_hecbench_master_layout_aos_i32(arg0, arg1, arg2, arg3, arg4):
    v0 = 64
    v1 = arg2 // v0
    v2 = int(v1)
    grid = (v2,)
    launch_hecbench_master_layout_aos_i32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

