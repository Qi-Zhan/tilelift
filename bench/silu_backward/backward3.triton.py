import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_silu_backward3_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 4
    v1 = 256
    v2 = 255
    v3 = -256
    v4 = -4
    v5 = -1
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
    v22 = tl.full((256,), v13, tl.int32)
    v23 = tl.full((256,), v11, tl.int32)
    mask0 = -v17 - v23 * 256 + v22 - 1 >= 0
    v24 = v21
    v25 = v24
    v26 = tl.full((256,), v8, tl.int32)
    v27 = v25 * v26
    v28 = tl.full((256,), v9, tl.float32)
    v29 = tl.expand_dims(v27, 1)
    v30 = tl.broadcast_to(v29, (256, 4))
    v31 = tl.arange(0, 4)
    v32 = tl.expand_dims(v31, 0)
    v33 = tl.broadcast_to(v32, (256, 4))
    v34 = v30 + v33
    v35 = arg0 + v34
    v36 = tl.expand_dims(mask0, 1)
    v37 = tl.broadcast_to(v36, (256, 4))
    v38 = tl.load(v35, mask=v37)
    v39 = tl.expand_dims(v28, 1)
    v40 = tl.broadcast_to(v39, (256, 4))
    v41 = arg1 + v34
    v42 = tl.load(v41, mask=v37)
    v43 = -v42
    v44 = tl.exp(v43)
    v45 = v44 + v40
    v46 = libdevice.fast_dividef(v40, v45)
    v47 = v40 - v46
    v48 = v42 * v47
    v49 = v48 + v40
    v50 = v46 * v49
    v51 = v38 * v50
    v52 = arg2 + v34
    tl.store(v52, v51, mask=v37)
    for v53 in range(0, 1):
        v54 = tl.full((256,), v5, tl.int32)
        v55 = v17 * v54
        v56 = tl.full((256,), v14, tl.int32)
        v57 = v55 + v56
        v58 = v13 * v4
        v59 = tl.full((256,), v58, tl.int32)
        v60 = v57 + v59
        v61 = v11 * v3
        v62 = tl.full((256,), v61, tl.int32)
        v63 = v60 + v62
        v64 = tl.full((256,), v2, tl.int32)
        v65 = v63 + v64
        v66 = tl.full((256,), v1, tl.int32)
        v67 = v65 // v66
        v68 = tl.full((256,), v53, tl.int32)
        v69 = v68 < v67
        v70 = v53 * v1
        v71 = tl.full((256,), v70, tl.int32)
        v72 = v71 + v17
        v73 = v13 * v0
        v74 = tl.full((256,), v73, tl.int32)
        v75 = v72 + v74
        v76 = v11 * v1
        v77 = tl.full((256,), v76, tl.int32)
        v78 = v75 + v77
        v79 = arg1 + v78
        v80 = tl.load(v79, mask=v69)
        v81 = -v80
        v82 = tl.exp(v81)
        v83 = v82 + v28
        v84 = libdevice.fast_dividef(v28, v83)
        v85 = v28 - v84
        v86 = v80 * v85
        v87 = v86 + v28
        v88 = v84 * v87
        v89 = arg0 + v78
        v90 = tl.load(v89, mask=v69)
        v91 = v90 * v88
        v92 = arg2 + v78
        tl.store(v92, v91, mask=v69)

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

