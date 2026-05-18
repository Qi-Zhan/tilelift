import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_silu_forward2_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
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
    v39 = -v38
    v40 = tl.exp(v39)
    v41 = tl.expand_dims(v28, 1)
    v42 = tl.broadcast_to(v41, (256, 4))
    v43 = v40 + v42
    v44 = libdevice.fast_dividef(v38, v43)
    v45 = arg1 + v34
    tl.store(v45, v44, mask=v37)
    for v46 in range(0, 1):
        v47 = tl.full((256,), v5, tl.int32)
        v48 = v17 * v47
        v49 = tl.full((256,), v14, tl.int32)
        v50 = v48 + v49
        v51 = v13 * v4
        v52 = tl.full((256,), v51, tl.int32)
        v53 = v50 + v52
        v54 = v11 * v3
        v55 = tl.full((256,), v54, tl.int32)
        v56 = v53 + v55
        v57 = tl.full((256,), v2, tl.int32)
        v58 = v56 + v57
        v59 = tl.full((256,), v1, tl.int32)
        v60 = v58 // v59
        v61 = tl.full((256,), v46, tl.int32)
        v62 = v61 < v60
        v63 = v46 * v1
        v64 = tl.full((256,), v63, tl.int32)
        v65 = v64 + v17
        v66 = v13 * v0
        v67 = tl.full((256,), v66, tl.int32)
        v68 = v65 + v67
        v69 = v11 * v1
        v70 = tl.full((256,), v69, tl.int32)
        v71 = v68 + v70
        v72 = arg0 + v71
        v73 = tl.load(v72, mask=v62)
        v74 = -v73
        v75 = tl.exp(v74)
        v76 = v75 + v28
        v77 = libdevice.fast_dividef(v73, v76)
        v78 = arg1 + v71
        tl.store(v78, v77, mask=v62)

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

