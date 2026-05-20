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
def launch_hecbench_master_silu_forward2_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 4
    v1 = 255
    v2 = -256
    v3 = -4
    v4 = -1
    v5 = 256
    v6 = 4
    v7 = 256
    v8 = 4
    v9 = 1.0
    v10 = tl.program_id(0)
    v11 = v10
    v12 = arg2 // v6
    v13 = v12
    v14 = arg2
    v15 = v10.to(tl.int64)
    v16 = v15 * v7
    v17 = tl.arange(0, 256)
    v18 = v17
    v19 = v18.to(tl.int64)
    v20 = tl.full((256,), v16, tl.int64)
    v21 = v20 + v19
    v22 = v11 * v5
    v23 = tl.full((256,), v22, tl.int32)
    v24 = v17 + v23
    v25 = tl.full((256,), v13, tl.int32)
    v26 = v24 < v25
    v27 = v21
    v28 = v27
    v29 = tl.full((256,), v8, tl.int32)
    v30 = v28 * v29
    v31 = tl.full((256,), v9, tl.float32)
    v32 = tl.expand_dims(v30, 1)
    v33 = tl.broadcast_to(v32, (256, 4))
    v34 = tl.arange(0, 4)
    v35 = tl.expand_dims(v34, 0)
    v36 = tl.broadcast_to(v35, (256, 4))
    v37 = v33 + v36
    v38 = arg0 + v37
    v39 = tl.expand_dims(v26, 1)
    v40 = tl.broadcast_to(v39, (256, 4))
    v41 = tl.load(v38, mask=v40)
    v42 = -v41
    v43 = tl.exp(v42)
    v44 = tl.expand_dims(v31, 1)
    v45 = tl.broadcast_to(v44, (256, 4))
    v46 = v43 + v45
    v47 = libdevice.fast_dividef(v41, v46)
    v48 = arg1 + v37
    tl.store(v48, v47, mask=v40)
    for v49 in range(0, 1):
        v50 = tl.full((256,), v4, tl.int32)
        v51 = v17 * v50
        v52 = tl.full((256,), v14, tl.int32)
        v53 = v51 + v52
        v54 = v13 * v3
        v55 = tl.full((256,), v54, tl.int32)
        v56 = v53 + v55
        v57 = v11 * v2
        v58 = tl.full((256,), v57, tl.int32)
        v59 = v56 + v58
        v60 = tl.full((256,), v1, tl.int32)
        v61 = v59 + v60
        v62 = tl.full((256,), v5, tl.int32)
        v63 = v61 // v62
        v64 = tl.full((256,), v49, tl.int32)
        v65 = v64 < v63
        v66 = v49 * v5
        v67 = tl.full((256,), v66, tl.int32)
        v68 = v17 + v67
        v69 = v68 + v23
        v70 = v13 * v0
        v71 = tl.full((256,), v70, tl.int32)
        v72 = v69 + v71
        v73 = arg0 + v72
        v74 = tl.load(v73, mask=v65)
        v75 = -v74
        v76 = tl.exp(v75)
        v77 = v76 + v31
        v78 = libdevice.fast_dividef(v74, v77)
        v79 = arg1 + v72
        tl.store(v79, v78, mask=v65)

def launch_hecbench_master_silu_forward2(arg0, arg1, arg2):
    v0 = 255
    v1 = 256
    v2 = 4
    v3 = arg2 // v2
    v4 = v3 + v0
    v5 = v4 // v1
    v6 = int(v5)
    v7 = int(v6)
    grid = (v7,)
    launch_hecbench_master_silu_forward2_kernel[grid](arg0, arg1, arg2, BLOCK=128)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

