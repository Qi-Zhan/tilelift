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
def launch_hecbench_master_f8cast_ref_e4m3_f32_u8_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 16384.0
    v1 = 256
    v2 = -1182793728
    v3 = -1006108673
    v4 = 24
    v5 = 1
    v6 = 20
    v7 = 1015021568
    v8 = 127
    v9 = -2147483648
    v10 = 1139802112
    v11 = tl.program_id(0)
    v12 = v11
    v13 = arg2
    v14 = tl.arange(0, 256)
    v15 = v12 * v1
    v16 = tl.full((256,), v15, tl.int32)
    v17 = v14 + v16
    v18 = tl.full((256,), v13, tl.int32)
    v19 = v17 < v18
    v20 = arg1 + v17
    v21 = tl.load(v20, mask=v19)
    v22 = v21.to(tl.int32, bitcast=True)
    v23 = tl.full((256,), v9, tl.int32)
    v24 = v22 & v23
    v25 = v22 ^ v24
    v26 = tl.full((256,), v10, tl.int32)
    v27 = v25 >= v26
    v28 = tl.full((256,), v7, tl.int32)
    v29 = v25 < v28
    v30 = v25.to(tl.float32, bitcast=True)
    v31 = tl.full((256,), v0, tl.float32)
    v32 = v30 + v31
    v33 = v32.to(tl.int32, bitcast=True)
    v34 = tl.full((256,), v2, tl.int32)
    v35 = v33 + v34
    v36 = v35.to(tl.int8)
    v37 = tl.full((256,), v6, tl.int32)
    v38 = v25 >> v37
    v39 = tl.full((256,), v5, tl.int32)
    v40 = v38 & v39
    v41 = v40.to(tl.int8)
    v42 = tl.full((256,), v3, tl.int32)
    v43 = v25 + v42
    v44 = v41.to(tl.int32)
    v45 = v43 + v44
    v46 = v45 >> v37
    v47 = v46.to(tl.int8)
    v48 = tl.where(v29, v36, v47)
    v49 = tl.full((256,), v8, tl.int8)
    v50 = tl.where(v27, v49, v48)
    v51 = tl.full((256,), v4, tl.int32)
    v52 = v24 >> v51
    v53 = v52.to(tl.int8)
    v54 = v50 | v53
    v55 = arg0 + v17
    tl.store(v55, v54, mask=v19)

def launch_hecbench_master_f8cast_ref_e4m3_f32_u8(arg0, arg1, arg2):
    v0 = 256
    v1 = 255
    v2 = arg2 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_f8cast_ref_e4m3_f32_u8_kernel[grid](arg0, arg1, arg2, BLOCK=128)

