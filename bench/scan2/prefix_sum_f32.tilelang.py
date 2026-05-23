import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")

@T.prim_func
def launch_hecbench_master_scan2_prefix_sum_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.int32, arg3: T.int32):
    with T.Kernel(1, threads=128) as block_x:
        v0 = -1
        v1 = True
        v2 = 1
        v3 = 2
        v4 = 1
        v5 = 0.0
        v6 = 0
        v7 = 2
        v8 = arg2 // v7
        v9 = T.cast(v8, T.int32)
        v10 = T.alloc_shared((256,), T.float32)
        v11 = T.alloc_shared((128,), T.int32)
        v12 = T.alloc_shared((128,), T.float32)
        v13 = T.alloc_shared((128,), T.float32)
        v14 = T.alloc_shared((128,), T.float32)
        v15 = T.alloc_shared((128,), T.float32)
        v16 = T.alloc_shared((128,), T.int32)
        # v18 = ptr(v10, _13)
        # v19 = ptr(arg1, _20)
        # v20 = ptr(v10, _20)
        for i0, i1 in T.Parallel(128, 2):
            if ((((0 + i0) < (v9)))):
                v10[(((((0 + i0) * (2)))) + (((0 + i1))))] = (T.if_then_else(((((0 + i0) < (v9)))), arg1[(((((0 + i0) * (2)))) + (((0 + i1))))], 0))
        # v22 = ptr(v10, _27)
        # v23 = ptr(v10, v6)
        v25 = T.alloc_fragment((128,), T.float32)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v9)):
                v25[i0] = v10[v6]
            else:
                v25[i0] = 0
        # v26 = ptr(v10, v2)
        # v28 = ptr(v11, _9)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v9)):
                v11[(0 + i0)] = (1)
        # v30 = ptr(v12, _9)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v9)):
                v12[(0 + i0)] = (v25[i0] + (T.if_then_else(((0 + i0) < (v9)), v10[v2], 0)))
        # v31 = ptr(v13, _9)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v9)):
                v13[(0 + i0)] = v25[i0]
        v32 = T.alloc_shared((1,), T.bool)
        v33 = T.alloc_fragment((128,), T.int32)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v9)):
                v33[i0] = v11[(0 + i0)]
            else:
                v33[i0] = 0
        # v35 = ptr(v32, v6)
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v9)) & ((0 + i0) == (0))):
                v32[v6] = (v33[i0] < (arg3))
        # v37 = ptr(v16, _9)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v9)):
                v16[(0 + i0)] = v33[i0]
        # v38 = ptr(v15, _9)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v9)):
                v15[(0 + i0)] = (T.if_then_else(((0 + i0) < (v9)), v12[(0 + i0)], 0))
        # v39 = ptr(v14, _9)
        for i0 in T.Parallel(128):
            if ((0 + i0) < (v9)):
                v14[(0 + i0)] = (T.if_then_else(((0 + i0) < (v9)), v13[(0 + i0)], 0))
        v40 = v32[v6]
        v41 = v40
        for _ in T.serial(8):
            if v41:
                # v43 = ptr(v16, _9)
                v44 = T.alloc_fragment((128,), T.int32)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v44[i0] = v16[(0 + i0)]
                    else:
                        v44[i0] = 0
                # v45 = ptr(v15, _9)
                # v46 = ptr(v14, _9)
                # v47 = ptr(v10, _69)
                v48 = T.alloc_fragment((128,), T.int32)
                for i0 in T.Parallel(128):
                    v48[i0] = (T.cast((((T.cast((0 + i0), T.int32)) * (2)) - v44[i0]), T.int32))
                v49 = T.alloc_fragment((128,), T.float32)
                for i0 in T.Parallel(128):
                    if (((0 + i0) < (v9)) & (((T.cast((0 + i0), T.int32)) * (2)) >= v44[i0])):
                        v49[i0] = v10[v48[i0]]
                    else:
                        v49[i0] = 0
                # v50 = ptr(v10, _75)
                v51 = T.alloc_fragment((128,), T.int32)
                for i0 in T.Parallel(128):
                    v51[i0] = (T.cast(((((T.cast((0 + i0), T.int32)) * (2)) + (1)) - v44[i0]), T.int32))
                v52 = T.alloc_fragment((128,), T.float32)
                for i0 in T.Parallel(128):
                    if (((0 + i0) < (v9)) & (((T.cast((0 + i0), T.int32)) * (2)) >= v44[i0])):
                        v52[i0] = v10[v51[i0]]
                    else:
                        v52[i0] = 0
                v53 = T.alloc_fragment((128,), T.float32)
                for i0 in T.Parallel(128):
                    v53[i0] = T.if_then_else((((T.cast((0 + i0), T.int32)) * (2)) >= v44[i0]), (v52[i0] + (T.if_then_else((((0 + i0) < (v9)) & (((T.cast((0 + i0), T.int32)) * (2)) >= v44[i0])), v10[(((0 + i0) * (2)) + (1))], 0))), (T.if_then_else(((0 + i0) < (v9)), v15[(0 + i0)], 0)))
                v54 = T.alloc_fragment((128,), T.float32)
                for i0 in T.Parallel(128):
                    v54[i0] = T.if_then_else((((T.cast((0 + i0), T.int32)) * (2)) >= v44[i0]), (v49[i0] + (T.if_then_else((((0 + i0) < (v9)) & (((T.cast((0 + i0), T.int32)) * (2)) >= v44[i0])), v10[((0 + i0) * (2))], 0))), (T.if_then_else(((0 + i0) < (v9)), v14[(0 + i0)], 0)))
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v10[((0 + i0) * (2))] = v54[i0]
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v10[(((0 + i0) * (2)) + (1))] = v53[i0]
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v11[(0 + i0)] = (v44[i0] * (2))
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v12[(0 + i0)] = v53[i0]
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v13[(0 + i0)] = v54[i0]
                v33 = T.alloc_fragment((128,), T.int32)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v33[i0] = v11[(0 + i0)]
                    else:
                        v33[i0] = 0
                # v35 = ptr(v32, v6)
                for i0 in T.Parallel(128):
                    if (((0 + i0) < (v9)) & ((0 + i0) == (0))):
                        v32[v6] = (v33[i0] < (arg3))
                # v37 = ptr(v16, _9)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v16[(0 + i0)] = v33[i0]
                # v38 = ptr(v15, _9)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v15[(0 + i0)] = (T.if_then_else(((0 + i0) < (v9)), v12[(0 + i0)], 0))
                # v39 = ptr(v14, _9)
                for i0 in T.Parallel(128):
                    if ((0 + i0) < (v9)):
                        v14[(0 + i0)] = (T.if_then_else(((0 + i0) < (v9)), v13[(0 + i0)], 0))
                v40 = v32[v6]
                v41 = v40
        # v56 = ptr(arg0, _13)
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v9)) & ((0) == (0 + i0))):
                arg0[((0 + i0) * (2))] = (0.0)
        # v58 = ptr(arg0, _27)
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v9)) & ((0) == (0 + i0))):
                arg0[(((0 + i0) * (2)) + (1))] = (T.if_then_else((((0 + i0) < (v9)) & ((0) == (0 + i0))), v10[((0 + i0) * (2))], 0))
        # v61 = ptr(v10, _52)
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v9)) & (((0) == (0 + i0)) != (True))):
                arg0[((0 + i0) * (2))] = (T.if_then_else((((0 + i0) < (v9)) & (((0) == (0 + i0)) != (True))), v10[(((0 + i0) * (2)) + (-1))], 0))
        for i0 in T.Parallel(128):
            if (((0 + i0) < (v9)) & (((0) == (0 + i0)) != (True))):
                arg0[(((0 + i0) * (2)) + (1))] = (T.if_then_else((((0 + i0) < (v9)) & (((0) == (0 + i0)) != (True))), v10[((0 + i0) * (2))], 0))

_compiled_launch_hecbench_master_scan2_prefix_sum_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_scan2_prefix_sum_f32
    if _compiled_launch_hecbench_master_scan2_prefix_sum_f32 is None:
        _compiled_launch_hecbench_master_scan2_prefix_sum_f32 = tilelang.compile(launch_hecbench_master_scan2_prefix_sum_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_scan2_prefix_sum_f32(*args)

