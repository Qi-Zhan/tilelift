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
    restore_value=["arg0"],
)
@triton.jit
def launch_hecbench_master_tensor_accessor_packed_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0.0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg3
    v5 = arg4
    v6 = tl.arange(0, 256)
    v7 = v3 * v0
    v8 = tl.full((256,), v7, tl.int32)
    v9 = v6 + v8
    v10 = tl.full((256,), v4, tl.int32)
    v11 = v9 < v10
    v12 = tl.full((256,), v1, tl.float32)
    v14 = v12
    for v13 in range(0, v5):
        v15 = tl.full((256,), v5, tl.int32)
        v16 = v9 * v15
        v17 = tl.full((256,), v13, tl.int32)
        v18 = v17 + v16
        v19 = arg1 + v18
        v20 = tl.load(v19, mask=v11)
        v21 = arg2 + v13
        v22 = v21 + tl.full((256,), 0, tl.int32)
        v25 = tl.max(v11.to(tl.int32), axis=0)
        v26 = v25 != 0
        v24 = tl.load(v21, mask=v26, other=0)
        v27 = tl.full((256,), v24, tl.float32)
        v23 = tl.where(v11, v27, tl.full((256,), 0, tl.float32))
        v28 = v20 * v23
        v29 = v14 + v28
        v30 = tl.where(v11, v29, v14)
        v14 = v30
    v31 = arg0 + v9
    tl.store(v31, v14, mask=v11)

def launch_hecbench_master_tensor_accessor_packed(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 255
    v1 = 256
    v2 = arg3 + v0
    v3 = v2 // v1
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_tensor_accessor_packed_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

