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
    restore_value=["arg2"],
)
@triton.jit
def launch_hecbench_master_silu_backward3_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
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
    v12 = arg3 // v6
    v13 = v12
    v14 = arg3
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
    v42 = tl.expand_dims(v31, 1)
    v43 = tl.broadcast_to(v42, (256, 4))
    v44 = arg1 + v37
    v45 = tl.load(v44, mask=v40)
    v46 = -v45
    v47 = tl.exp(v46)
    v48 = v47 + v43
    v49 = libdevice.fast_dividef(v43, v48)
    v50 = v43 - v49
    v51 = v45 * v50
    v52 = v51 + v43
    v53 = v49 * v52
    v54 = v41 * v53
    v55 = arg2 + v37
    tl.store(v55, v54, mask=v40)
    for v56 in range(0, 1):
        v57 = tl.full((256,), v4, tl.int32)
        v58 = v17 * v57
        v59 = tl.full((256,), v14, tl.int32)
        v60 = v58 + v59
        v61 = v13 * v3
        v62 = tl.full((256,), v61, tl.int32)
        v63 = v60 + v62
        v64 = v11 * v2
        v65 = tl.full((256,), v64, tl.int32)
        v66 = v63 + v65
        v67 = tl.full((256,), v1, tl.int32)
        v68 = v66 + v67
        v69 = tl.full((256,), v5, tl.int32)
        v70 = v68 // v69
        v71 = tl.full((256,), v56, tl.int32)
        v72 = v71 < v70
        v73 = v56 * v5
        v74 = tl.full((256,), v73, tl.int32)
        v75 = v17 + v74
        v76 = v75 + v23
        v77 = v13 * v0
        v78 = tl.full((256,), v77, tl.int32)
        v79 = v76 + v78
        v80 = arg1 + v79
        v81 = tl.load(v80, mask=v72)
        v82 = -v81
        v83 = tl.exp(v82)
        v84 = v83 + v31
        v85 = libdevice.fast_dividef(v31, v84)
        v86 = v31 - v85
        v87 = v81 * v86
        v88 = v87 + v31
        v89 = v85 * v88
        v90 = arg0 + v79
        v91 = tl.load(v90, mask=v72)
        v92 = v91 * v89
        v93 = arg2 + v79
        tl.store(v93, v92, mask=v72)

def launch_hecbench_master_silu_backward3(arg0, arg1, arg2, arg3):
    v0 = 255
    v1 = 256
    v2 = 4
    v3 = arg3 // v2
    v4 = v3 + v0
    v5 = v4 // v1
    v6 = int(v5)
    v7 = int(v6)
    grid = (v7,)
    launch_hecbench_master_silu_backward3_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

