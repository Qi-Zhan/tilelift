import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_upsample_forward1_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0
    v2 = 2
    v3 = 2
    v4 = tl.program_id(0)
    v5 = v4
    v6 = arg2.to(tl.int64)
    v7 = arg3.to(tl.int64)
    v8 = v6 * v7
    v9 = arg4.to(tl.int64)
    v10 = arg5.to(tl.int64)
    v11 = arg5
    v12 = v9 * v3
    v13 = v10 * v3
    v14 = v12 * v13
    v15 = v9 * v10
    v16 = v7 * v15
    v17 = v8 * v15
    v18 = v17
    v19 = v11 * v2
    v20 = v4.to(tl.int64)
    v21 = v20 * v0
    v22 = tl.arange(0, 256)
    v23 = v22
    v24 = v23.to(tl.int64)
    v25 = tl.full((256,), v21, tl.int64)
    v26 = v25 + v24
    v27 = tl.full((256,), v10, tl.int64)
    v28 = v26 % v27
    v29 = v28
    v30 = v26
    v31 = tl.full((256,), v11, tl.int32)
    v32 = v30 % v31
    v33 = v32 + v31
    v34 = tl.full((256,), v1, tl.int32)
    v35 = v32 < v34
    v36 = tl.where(v35, v33, v32)
    v37 = v26 // v27
    v38 = tl.full((256,), v9, tl.int64)
    v39 = v37 % v38
    v40 = tl.full((256,), v3, tl.int64)
    v41 = v39 * v40
    v42 = tl.full((256,), v13, tl.int64)
    v43 = v41 * v42
    v44 = v43
    v45 = v39 * v27
    v46 = v45
    v47 = tl.full((256,), v15, tl.int64)
    v48 = v26 // v47
    v49 = tl.full((256,), v7, tl.int64)
    v50 = v48 % v49
    v51 = tl.full((256,), v14, tl.int64)
    v52 = v50 * v51
    v53 = v52
    v54 = v50 * v47
    v55 = v54
    v56 = tl.full((256,), v16, tl.int64)
    v57 = v26 // v56
    v58 = v57 * v49
    v59 = v58 * v51
    v60 = v59
    v61 = v58 * v47
    v62 = v61
    v63 = tl.full((256,), v18, tl.int32)
    v64 = tl.full((256,), v5, tl.int32)
    mask0 = -v22 - v64 * 256 + v63 - 1 >= 0
    v65 = v62 + v55
    v66 = v65 + v46
    v67 = v66 + v36
    v68 = arg1 + v67
    v69 = tl.load(v68, mask=mask0)
    v70 = tl.full((256,), v2, tl.int32)
    v71 = v29 * v70
    v72 = tl.arange(0, 2)
    v73 = tl.expand_dims(v72, 1)
    v74 = tl.broadcast_to(v73, (2, 2))
    v75 = tl.expand_dims(v74, 0)
    v76 = tl.broadcast_to(v75, (256, 2, 2))
    v77 = tl.expand_dims(v60, 1)
    v78 = tl.broadcast_to(v77, (256, 2))
    v79 = tl.expand_dims(v78, 1)
    v80 = tl.broadcast_to(v79, (256, 2, 2))
    v81 = v76 + v80
    v82 = tl.expand_dims(v53, 1)
    v83 = tl.broadcast_to(v82, (256, 2))
    v84 = tl.expand_dims(v83, 1)
    v85 = tl.broadcast_to(v84, (256, 2, 2))
    v86 = v81 + v85
    v87 = tl.expand_dims(v44, 1)
    v88 = tl.broadcast_to(v87, (256, 2))
    v89 = tl.expand_dims(v88, 1)
    v90 = tl.broadcast_to(v89, (256, 2, 2))
    v91 = v86 + v90
    v92 = tl.expand_dims(v71, 1)
    v93 = tl.broadcast_to(v92, (256, 2))
    v94 = tl.expand_dims(v93, 1)
    v95 = tl.broadcast_to(v94, (256, 2, 2))
    v96 = v91 + v95
    v97 = tl.expand_dims(v72, 0)
    v98 = tl.expand_dims(v97, 0)
    v99 = tl.broadcast_to(v98, (256, 2, 2))
    v100 = tl.full((256, 2, 2), v19, tl.int32)
    v101 = v99 * v100
    v102 = v96 + v101
    v103 = arg0 + v102
    v104 = tl.expand_dims(v69, 1)
    v105 = tl.broadcast_to(v104, (256, 2))
    v106 = tl.expand_dims(v105, 1)
    v107 = tl.broadcast_to(v106, (256, 2, 2))
    v108 = tl.expand_dims(mask0, 1)
    v109 = tl.broadcast_to(v108, (256, 2))
    v110 = tl.expand_dims(v109, 1)
    v111 = tl.broadcast_to(v110, (256, 2, 2))
    tl.store(v103, v107, mask=v111)

def launch_hecbench_master_upsample_forward1(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 255
    v1 = 256
    v2 = int(arg2)
    v3 = int(arg3)
    v4 = v2 * v3
    v5 = int(arg4)
    v6 = v4 * v5
    v7 = int(arg5)
    v8 = v6 * v7
    v9 = v8 + v0
    v10 = v9 // v1
    v11 = int(v10)
    v12 = int(v11)
    grid = (v12,)
    launch_hecbench_master_upsample_forward1_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

