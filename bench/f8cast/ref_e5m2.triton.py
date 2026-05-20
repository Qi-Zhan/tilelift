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
def launch_hecbench_master_f8cast_ref_e5m2_f32_u8_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 128.0
    v1 = 256
    v2 = -938475521
    v3 = 24
    v4 = 1
    v5 = 21
    v6 = -2147483648
    v7 = -1124073472
    v8 = 947912704
    v9 = 124
    v10 = 127
    v11 = 2139095040
    v12 = 1199570944
    v13 = tl.program_id(0)
    v14 = v13
    v15 = arg2
    v16 = tl.arange(0, 256)
    v17 = v14 * v1
    v18 = tl.full((256,), v17, tl.int32)
    v19 = v16 + v18
    v20 = tl.full((256,), v15, tl.int32)
    v21 = v19 < v20
    v22 = arg1 + v19
    v23 = tl.load(v22, mask=v21)
    v24 = v23.to(tl.int32, bitcast=True)
    v25 = tl.full((256,), v6, tl.int32)
    v26 = v24 & v25
    v27 = v24 ^ v26
    v28 = tl.full((256,), v12, tl.int32)
    v29 = v27 >= v28
    v30 = tl.full((256,), v11, tl.int32)
    v31 = v27 > v30
    v32 = tl.full((256,), v10, tl.int8)
    v33 = tl.full((256,), v9, tl.int8)
    v34 = tl.where(v31, v32, v33)
    v35 = tl.full((256,), v8, tl.int32)
    v36 = v27 < v35
    v37 = v27.to(tl.float32, bitcast=True)
    v38 = tl.full((256,), v0, tl.float32)
    v39 = v37 + v38
    v40 = v39.to(tl.int32, bitcast=True)
    v41 = tl.full((256,), v7, tl.int32)
    v42 = v40 + v41
    v43 = v42.to(tl.int8)
    v44 = tl.full((256,), v5, tl.int32)
    v45 = v27 >> v44
    v46 = tl.full((256,), v4, tl.int32)
    v47 = v45 & v46
    v48 = tl.full((256,), v2, tl.int32)
    v49 = v27 + v48
    v50 = v49 + v47
    v51 = v50 >> v44
    v52 = v51.to(tl.int8)
    v53 = tl.where(v36, v43, v52)
    v54 = tl.where(v29, v34, v53)
    v55 = tl.full((256,), v3, tl.int32)
    v56 = v26 >> v55
    v57 = v56.to(tl.int8)
    v58 = v54 | v57
    v59 = arg0 + v19
    tl.store(v59, v58, mask=v21)

def launch_hecbench_master_f8cast_ref_e5m2_f32_u8(arg0, arg1, arg2):
    v0 = 256
    v1 = 255
    v2 = arg2 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_f8cast_ref_e5m2_f32_u8_kernel[grid](arg0, arg1, arg2, BLOCK=128)

