import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D4_0 = T.dynamic("D4_0")

@T.prim_func
def launch_hecbench_master_scan2_scan_large_arrays_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32, arg4: T.Tensor((D4_0,), T.float32)):
    v0 = arg2 // arg3
    v1 = T.cast(v0, T.int32)
    with T.Kernel(v1, threads=128) as block_x:
        v2 = -1
        v3 = True
        v4 = 1
        v5 = 2
        v6 = 2
        v7 = 0
        v8 = 1
        v9 = 0.0
        v10 = block_x
        v11 = T.cast(v10, T.int32)
        v12 = arg3 // v6
        v13 = T.cast(v12, T.int32)
        v14 = T.cast(arg3, T.int32)
        v15 = T.alloc_shared((256,), T.float32)
        v16 = T.alloc_shared((128,), T.int32)
        v17 = T.alloc_shared((128,), T.float32)
        v18 = T.alloc_shared((128,), T.float32)
        v19 = T.alloc_shared((128,), T.float32)
        v20 = T.alloc_shared((128,), T.float32)
        v21 = T.alloc_shared((128,), T.int32)
        v23 = v11 * v13
        v24 = v23 * v5
        # v25 = ptr(v15, _16)
        # v26 = ptr(arg1, _27)
        # v27 = ptr(v15, _34)
        for i0, i1 in T.Parallel(128, 2):
            if ((((0 + i0) < (v13)))):
                v15[(((((0 + i0) * (2)))) + (((0 + i1))))] = (T.if_then_else(((((0 + i0) < (v13)))), arg1[((((((0 + i0) * (2)) + (v24)))) + (((0 + i1))))], 0))
        # v29 = ptr(v15, _38)
        # v30 = ptr(v15, v7)
        v32 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                v32[i0] = v15[v7]
            else:
                v32[i0] = 0
        # v33 = ptr(v15, v4)
        # v35 = ptr(v16, _12)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                v16[(0 + i0)] = (1)
        # v37 = ptr(v17, _12)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                v17[(0 + i0)] = (v32[i0] + (T.if_then_else(((0 + i0) < (v13)), v15[v4], 0)))
        # v38 = ptr(v18, _12)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                v18[(0 + i0)] = v32[i0]
        v39 = T.alloc_shared((1,), T.bool)
        v40 = T.alloc_fragment((128,), T.int32)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                v40[i0] = v16[(0 + i0)]
            else:
                v40[i0] = 0
        # v42 = ptr(v39, v7)
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v13)) & ((0 + i0) == (0))):
                v39[v7] = (v40[i0] < (arg3))
        # v44 = ptr(v21, _12)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                v21[(0 + i0)] = v40[i0]
        # v45 = ptr(v20, _12)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                v20[(0 + i0)] = (T.if_then_else(((0 + i0) < (v13)), v17[(0 + i0)], 0))
        # v46 = ptr(v19, _12)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                v19[(0 + i0)] = (T.if_then_else(((0 + i0) < (v13)), v18[(0 + i0)], 0))
        v47 = v39[v7]
        v48 = v47
        for _ in T.serial(8):
            if v48:
                # v50 = ptr(v21, _12)
                v51 = T.alloc_fragment((128,), T.int32)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v51[i0] = v21[(0 + i0)]
                    else:
                        v51[i0] = 0
                # v52 = ptr(v20, _12)
                # v53 = ptr(v19, _12)
                # v54 = ptr(v15, _86)
                v55 = T.alloc_fragment((128,), T.int32)
                for i0 in T.Parallel(128):
                    v55[i0] = (T.cast((((T.cast((0 + i0), T.int32)) * (2)) - v51[i0]), T.int32))
                v56 = T.alloc_fragment((128,), T.float32)
                for i0 in T.Parallel(128):
                    if (((0 + i0) < (v13)) & (((T.cast((0 + i0), T.int32)) * (2)) >= v51[i0])):
                        v56[i0] = v15[v55[i0]]
                    else:
                        v56[i0] = 0
                # v57 = ptr(v15, _92)
                v58 = T.alloc_fragment((128,), T.int32)
                for i0 in T.Parallel(128):
                    v58[i0] = (T.cast(((((T.cast((0 + i0), T.int32)) * (2)) + (1)) - v51[i0]), T.int32))
                v59 = T.alloc_fragment((128,), T.float32)
                for i0 in T.Parallel(128):
                    if (((0 + i0) < (v13)) & (((T.cast((0 + i0), T.int32)) * (2)) >= v51[i0])):
                        v59[i0] = v15[v58[i0]]
                    else:
                        v59[i0] = 0
                v60 = T.alloc_fragment((128,), T.float32)
                for i0 in T.Parallel(128):
                    v60[i0] = T.if_then_else((((T.cast((0 + i0), T.int32)) * (2)) >= v51[i0]), (v59[i0] + (T.if_then_else((((0 + i0) < (v13)) & (((T.cast((0 + i0), T.int32)) * (2)) >= v51[i0])), v15[(((0 + i0) * (2)) + (1))], 0))), (T.if_then_else(((0 + i0) < (v13)), v20[(0 + i0)], 0)))
                v61 = T.alloc_fragment((128,), T.float32)
                for i0 in T.Parallel(128):
                    v61[i0] = T.if_then_else((((T.cast((0 + i0), T.int32)) * (2)) >= v51[i0]), (v56[i0] + (T.if_then_else((((0 + i0) < (v13)) & (((T.cast((0 + i0), T.int32)) * (2)) >= v51[i0])), v15[((0 + i0) * (2))], 0))), (T.if_then_else(((0 + i0) < (v13)), v19[(0 + i0)], 0)))
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v15[((0 + i0) * (2))] = v61[i0]
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v15[(((0 + i0) * (2)) + (1))] = v60[i0]
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v16[(0 + i0)] = (v51[i0] * (2))
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v17[(0 + i0)] = v60[i0]
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v18[(0 + i0)] = v61[i0]
                v40 = T.alloc_fragment((128,), T.int32)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v40[i0] = v16[(0 + i0)]
                    else:
                        v40[i0] = 0
                # v42 = ptr(v39, v7)
                for i0 in T.Parallel(128):
                    if (((0 + i0) < (v13)) & ((0 + i0) == (0))):
                        v39[v7] = (v40[i0] < (arg3))
                # v44 = ptr(v21, _12)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v21[(0 + i0)] = v40[i0]
                # v45 = ptr(v20, _12)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v20[(0 + i0)] = (T.if_then_else(((0 + i0) < (v13)), v17[(0 + i0)], 0))
                # v46 = ptr(v19, _12)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v13)):
                        v19[(0 + i0)] = (T.if_then_else(((0 + i0) < (v13)), v18[(0 + i0)], 0))
                v47 = v39[v7]
                v48 = v47
        v62 = v14 + v2
        # v63 = ptr(v15, v62)
        # v65 = ptr(arg4, v11)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v13)):
                arg4[v11] = (T.if_then_else(((0 + i0) < (v13)), v15[v62], 0))
        # v68 = ptr(arg0, _20)
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v13)) & ((0) == (0 + i0))):
                arg0[(((0 + i0) * (2)) + (v24))] = (0.0)
        # v70 = ptr(arg0, _37)
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v13)) & ((0) == (0 + i0))):
                arg0[((((0 + i0) * (2)) + (v24)) + (1))] = (T.if_then_else((((0 + i0) < (v13)) & ((0) == (0 + i0))), v15[((0 + i0) * (2))], 0))
        # v73 = ptr(v15, _69)
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v13)) & (((0) == (0 + i0)) != (True))):
                arg0[(((0 + i0) * (2)) + (v24))] = (T.if_then_else((((0 + i0) < (v13)) & (((0) == (0 + i0)) != (True))), v15[(((0 + i0) * (2)) + (-1))], 0))
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v13)) & (((0) == (0 + i0)) != (True))):
                arg0[((((0 + i0) * (2)) + (v24)) + (1))] = (T.if_then_else((((0 + i0) < (v13)) & (((0) == (0 + i0)) != (True))), v15[((0 + i0) * (2))], 0))

_compiled_launch_hecbench_master_scan2_scan_large_arrays_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_scan2_scan_large_arrays_f32
    if _compiled_launch_hecbench_master_scan2_scan_large_arrays_f32 is None:
        _compiled_launch_hecbench_master_scan2_scan_large_arrays_f32 = tilelang.compile(launch_hecbench_master_scan2_scan_large_arrays_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_scan2_scan_large_arrays_f32(*args)

