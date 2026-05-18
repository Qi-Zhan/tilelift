import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_vadd_base_f16_type_repaired_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 256
    v1 = tl.program_id(0)
    v2 = v1
    v3 = arg3
    v4 = tl.arange(0, 256)
    v5 = tl.full((256,), v3, tl.int32)
    v6 = tl.full((256,), v2, tl.int32)
    mask0 = -v4 - v6 * 256 + v5 - 1 >= 0
    v7 = v2 * v0
    v8 = tl.full((256,), v7, tl.int32)
    v9 = v4 + v8
    v10 = arg0 + v9
    v11 = tl.load(v10, mask=mask0)
    v12 = arg1 + v9
    v13 = tl.load(v12, mask=mask0)
    v14 = v11 + v13
    v15 = arg2 + v9
    tl.store(v15, v14, mask=mask0)

def launch_hecbench_master_vadd_base_f16_type_repaired(arg0, arg1, arg2, arg3):
    v0 = 256
    v1 = 255
    v2 = arg3 + v1
    v3 = v2 // v0
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_vadd_base_f16_type_repaired_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

