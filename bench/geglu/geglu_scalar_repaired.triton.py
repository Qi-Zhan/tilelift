import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_geglu_scalar_repaired_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 1280
    v1 = 256
    v2 = 1.0
    v3 = 0.5
    v4 = 0.707106769
    v5 = tl.program_id(0)
    v6 = v5
    v7 = arg2
    v8 = tl.arange(0, 256)
    v9 = tl.full((256,), v7, tl.int32)
    v10 = tl.full((256,), v6, tl.int32)
    mask0 = -v8 - v10 * 256 + v9 * 1280 - 1 >= 0
    v11 = v6 * v1
    v12 = tl.full((256,), v11, tl.int32)
    v13 = v8 + v12
    v14 = tl.full((256,), v0, tl.int32)
    v15 = v13 // v14
    v16 = v15 * v14
    v17 = v13 + v16
    v18 = arg1 + v17
    v19 = tl.load(v18, mask=mask0)
    v20 = v17 + v14
    v21 = arg1 + v20
    v22 = tl.load(v21, mask=mask0)
    v23 = tl.full((256,), v3, tl.float32)
    v24 = v22 * v23
    v25 = tl.full((256,), v4, tl.float32)
    v26 = v22 * v25
    v27 = libdevice.erf(v26)
    v28 = tl.full((256,), v2, tl.float32)
    v29 = v27 + v28
    v30 = v24 * v29
    v31 = v19 * v30
    v32 = arg0 + v13
    tl.store(v32, v31, mask=mask0)

def launch_hecbench_master_geglu_scalar_repaired(arg0, arg1, arg2):
    v0 = 1280
    v1 = 256
    v2 = 255
    v3 = arg2 * v0
    v4 = v3 + v2
    v5 = v4 // v1
    v6 = int(v5)
    v7 = int(v6)
    grid = (v7,)
    launch_hecbench_master_geglu_scalar_repaired_kernel[grid](arg0, arg1, arg2, BLOCK=128)

