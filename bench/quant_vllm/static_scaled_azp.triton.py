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
def launch_hecbench_master_quant_vllm_static_scaled_azp_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 5137
    v1 = 1024
    v2 = 6160
    v3 = -1
    v4 = -2147483648
    v5 = 2147483647
    v6 = 2.14748365E+9
    v7 = -2.14748365E+9
    v8 = -128
    v9 = 127
    v10 = tl.program_id(0)
    v11 = v10
    v12 = tl.arange(0, 1024)
    for v13 in range(0, 6):
        v14 = tl.full((1024,), v3, tl.int32)
        v15 = v12 * v14
        v16 = tl.full((1024,), v2, tl.int32)
        v17 = v15 + v16
        v18 = tl.full((1024,), v1, tl.int32)
        v19 = v17 // v18
        v20 = tl.full((1024,), v13, tl.int32)
        v21 = v20 < v19
        v22 = v11 * v0
        v23 = tl.full((1024,), v22, tl.int32)
        v24 = v12 + v23
        v25 = v13 * v1
        v26 = tl.full((1024,), v25, tl.int32)
        v27 = v24 + v26
        v28 = arg0 + v27
        v29 = tl.load(v28, mask=v21)
        v30 = tl.full((1024,), arg4, tl.float32)
        v31 = libdevice.fast_dividef(v29, v30)
        v32 = libdevice.nearbyint(v31)
        v33 = tl.full((1024,), v6, tl.float32)
        v34 = v32 >= v33
        v35 = tl.full((1024,), v7, tl.float32)
        v36 = v32 <= v35
        v37 = v32.to(tl.int32)
        v38 = tl.full((1024,), v4, tl.int32)
        v39 = tl.where(v36, v38, v37)
        v40 = tl.full((1024,), v5, tl.int32)
        v41 = tl.where(v34, v40, v39)
        v42 = tl.full((1024,), arg5, tl.int32)
        v43 = v41 + v42
        v44 = tl.full((1024,), v8, tl.int32)
        v45 = v43 < v44
        v46 = tl.where(v45, v44, v43)
        v47 = tl.full((1024,), v9, tl.int32)
        v48 = v46 > v47
        v49 = tl.where(v48, v47, v46)
        v50 = v49.to(tl.int8)
        v51 = arg1 + v27
        tl.store(v51, v50, mask=v21)

def launch_hecbench_master_quant_vllm_static_scaled_azp_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = int(arg3)
    grid = (v0,)
    launch_hecbench_master_quant_vllm_static_scaled_azp_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

