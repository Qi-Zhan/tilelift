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
def launch_hecbench_master_upsample_forward1_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 256
    v2 = 0
    v3 = 2
    v4 = 2
    v5 = tl.program_id(0)
    v6 = v5
    v7 = arg2
    v8 = arg3
    v9 = v7 * v8
    v10 = arg4
    v11 = arg5
    v12 = arg5
    v13 = v10 * v4
    v14 = v11 * v4
    v15 = v13 * v14
    v16 = v10 * v11
    v17 = v8 * v16
    v18 = v9 * v16
    v19 = v18
    v20 = v12 * v3
    v21 = v5.to(tl.int64)
    v22 = v21 * v1
    v23 = tl.arange(0, 256)
    v24 = v23
    v25 = v24.to(tl.int64)
    v26 = tl.full((256,), v22, tl.int64)
    v27 = v26 + v25
    v28 = tl.full((256,), v11, tl.int64)
    v29 = v27 % v28
    v30 = v29
    v31 = v27
    v32 = tl.full((256,), v12, tl.int32)
    v33 = v31 % v32
    v34 = v33 + v32
    v35 = tl.full((256,), v2, tl.int32)
    v36 = v33 < v35
    v37 = tl.where(v36, v34, v33)
    v38 = v27 // v28
    v39 = tl.full((256,), v10, tl.int64)
    v40 = v38 % v39
    v41 = tl.full((256,), v4, tl.int64)
    v42 = v40 * v41
    v43 = tl.full((256,), v14, tl.int64)
    v44 = v42 * v43
    v45 = v44
    v46 = v40 * v28
    v47 = v46
    v48 = tl.full((256,), v16, tl.int64)
    v49 = v27 // v48
    v50 = tl.full((256,), v8, tl.int64)
    v51 = v49 % v50
    v52 = tl.full((256,), v15, tl.int64)
    v53 = v51 * v52
    v54 = v53
    v55 = v51 * v48
    v56 = v55
    v57 = tl.full((256,), v17, tl.int64)
    v58 = v27 // v57
    v59 = v58 * v50
    v60 = v59 * v52
    v61 = v60
    v62 = v59 * v48
    v63 = v62
    v64 = v6 * v0
    v65 = tl.full((256,), v64, tl.int32)
    v66 = v23 + v65
    v67 = tl.full((256,), v19, tl.int32)
    v68 = v66 < v67
    v69 = v63 + v56
    v70 = v69 + v47
    v71 = v70 + v37
    v72 = arg1 + v71
    v73 = tl.load(v72, mask=v68)
    v74 = tl.full((256,), v3, tl.int32)
    v75 = v30 * v74
    v76 = tl.arange(0, 2)
    v77 = tl.expand_dims(v76, 1)
    v78 = tl.broadcast_to(v77, (2, 2))
    v79 = tl.expand_dims(v78, 0)
    v80 = tl.broadcast_to(v79, (256, 2, 2))
    v81 = tl.expand_dims(v61, 1)
    v82 = tl.broadcast_to(v81, (256, 2))
    v83 = tl.expand_dims(v82, 1)
    v84 = tl.broadcast_to(v83, (256, 2, 2))
    v85 = v80 + v84
    v86 = tl.expand_dims(v54, 1)
    v87 = tl.broadcast_to(v86, (256, 2))
    v88 = tl.expand_dims(v87, 1)
    v89 = tl.broadcast_to(v88, (256, 2, 2))
    v90 = v85 + v89
    v91 = tl.expand_dims(v45, 1)
    v92 = tl.broadcast_to(v91, (256, 2))
    v93 = tl.expand_dims(v92, 1)
    v94 = tl.broadcast_to(v93, (256, 2, 2))
    v95 = v90 + v94
    v96 = tl.expand_dims(v75, 1)
    v97 = tl.broadcast_to(v96, (256, 2))
    v98 = tl.expand_dims(v97, 1)
    v99 = tl.broadcast_to(v98, (256, 2, 2))
    v100 = v95 + v99
    v101 = tl.expand_dims(v76, 0)
    v102 = tl.expand_dims(v101, 0)
    v103 = tl.broadcast_to(v102, (256, 2, 2))
    v104 = tl.full((256, 2, 2), v20, tl.int32)
    v105 = v103 * v104
    v106 = v100 + v105
    v107 = arg0 + v106
    v108 = tl.expand_dims(v73, 1)
    v109 = tl.broadcast_to(v108, (256, 2))
    v110 = tl.expand_dims(v109, 1)
    v111 = tl.broadcast_to(v110, (256, 2, 2))
    v112 = tl.expand_dims(v68, 1)
    v113 = tl.broadcast_to(v112, (256, 2))
    v114 = tl.expand_dims(v113, 1)
    v115 = tl.broadcast_to(v114, (256, 2, 2))
    tl.store(v107, v111, mask=v115)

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

